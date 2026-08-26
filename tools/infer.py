import sys
import os
import argparse
import numpy as np
import torch
import torch.distributed as dist
from easydict import EasyDict
from PIL import Image
import cv2
from torchvision.ops import batched_nms
import matplotlib.pyplot as plt
import glob
import torch.nn.functional as F

sys.path.insert(0, './')

from stereo.utils import common_utils
from stereo.modeling.models.lightstereo.trainer import Trainer
from stereo.utils.disp_color import disp_to_color
from stereo.datasets.dataset_template import build_transform_by_cfg
from stereo.modeling.models.lightstereo.infer_module import crop_mask, tensor2SEG, scale_boxes, process_mask_native, remove_right_top_padding
from stereo.utils.class_schema import KITTI_INSTANCE_CLASS_NAMES, model_ids_to_annotation_ids
import time

total_time = 0

# 类别名称
class_names = list(KITTI_INSTANCE_CLASS_NAMES)

# 为每个类别指定固定的颜色（BGR）
# 如果扩展类别或没有命中映射，将自动使用可重复的哈希颜色
CLASS_COLORS = {
    0: (128, 128, 128),  # none -> gray
    1: (0, 0, 255),      # car -> red
    2: (0, 165, 255),    # trunk(=truck) -> orange
    3: (0, 255, 255),    # bus -> yellow
    4: (255, 0, 255),    # bicycle -> magenta
    5: (0, 255, 0),      # person -> green
}

def _hashed_color(idx: int):
    # 生成一个可重复的哈希颜色（BGR，避免过暗）
    rng = np.random.default_rng(seed=idx + 12345)
    base = rng.integers(low=64, high=256, size=3, dtype=np.int32)
    return int(base[0]), int(base[1]), int(base[2])

def get_class_color(cls_idx: int):
    # 返回该类的BGR颜色
    if cls_idx in CLASS_COLORS:
        return CLASS_COLORS[cls_idx]
    return _hashed_color(int(cls_idx))

def map_boxes_back_right_top_pad(boxes_xyxy, in_h, in_w, H0, W0, th, tw):
    """
    专门为 RightTopPad 设计的映射函数
    boxes_xyxy: 模型输出的边界框坐标（基于填充后图像）
    in_h, in_w: 模型输入的高度和宽度（填充后尺寸）
    H0, W0: 原始图像的高度和宽度
    th, tw: 目标高度和宽度（384, 1248）
    """
    if not torch.is_tensor(boxes_xyxy):
        boxes = torch.as_tensor(boxes_xyxy, dtype=torch.float32)
    else:
        boxes = boxes_xyxy.clone().float()
    
    # 计算填充量（与 RightTopPad 一致）
    pad_top = max(0, th - H0)  # 顶部填充
    pad_left = 0               # 左侧填充（始终为0）
    
    # 计算缩放比例（如果有的话）
    # 注意：RightTopPad 只做填充，不做缩放，所以 r=1
    r = 1.0
    
    # 映射坐标
    boxes[:, [0, 2]] -= pad_left
    boxes[:, [1, 3]] -= pad_top
    boxes[:, :4] /= r
    
    # 裁剪到原始图像范围内
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp_(0, W0 - 1)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp_(0, H0 - 1)
    
    return boxes

def process_mask_native_right_top_pad(protos, masks_in, bboxes, shape, th, tw):
    """
    专门为 RightTopPad 设计的 mask 处理函数
    """
    c, mh, mw = protos.shape  # CHW
    masks = (masks_in @ protos.float().view(c, -1)).view(-1, mh, mw)
    
    # 上采样到目标尺寸 (th, tw)
    masks = F.interpolate(masks.unsqueeze(1), (th, tw), mode="bilinear", align_corners=False).squeeze(1)
    
    # 计算填充量
    H0, W0 = shape
    pad_top = max(0, th - H0)
    pad_right = max(0, tw - W0)
    
    # 裁剪掉填充部分，只保留原始图像区域
    pad_right = max(0, tw - W0)
    masks = remove_right_top_padding(masks, (H0, W0), (th, tw))
    
    # 根据边界框进一步裁剪 mask
    masks = crop_mask(masks, bboxes)
    
    return masks.gt_(0.0)


def draw_boxes_and_masks_on_image_bgr(
    image_bgr,
    classes,
    confidence,
    boxes,
    masks=None,
    class_names=None,
    confidence_threshold=0.5,
    mask_alpha=0.5,
    out_path="result.jpg"
):
    img = image_bgr.copy()
    H, W = img.shape[:2]

    if torch.is_tensor(classes):
        classes = classes.detach().cpu().numpy().astype(int)
    else:
        classes = np.asarray(classes).astype(int)
    if torch.is_tensor(confidence):
        confidence = confidence.detach().cpu().numpy().astype(float)
    else:
        confidence = np.asarray(confidence).astype(float)
    if torch.is_tensor(boxes):
        boxes = boxes.detach().cpu().numpy().astype(float)
    else:
        boxes = np.asarray(boxes).astype(float)

    overlay = img.copy()

    if masks is not None:
        # 根据置信度排序（高到低），优先保证高置信度实例显示
        valid_indices = [i for i in range(len(classes)) if confidence[i] >= confidence_threshold]
        if len(valid_indices) == 0:
            valid_indices = range(len(classes))
        order = np.argsort(-confidence[valid_indices])  # 高置信度优先
        valid_indices = [valid_indices[i] for i in order]

        painted_mask = np.zeros((H, W), dtype=bool)  # 标记已被mask区域

        for i in valid_indices:
            # 提取mask
            if torch.is_tensor(masks):
                mask_i = masks[i].detach().cpu().numpy()
            else:
                mask_i = masks[i]
            # 确保尺寸正确
            if mask_i.ndim != 2:
                mask_i = cv2.resize(
                    mask_i.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST
                )
            m_bool = (mask_i > 0.5)
            # 只画还未被其他目标占有的部分
            m_unpainted = np.logical_and(m_bool, np.logical_not(painted_mask))
            if not m_unpainted.any():
                continue
            painted_mask[m_unpainted] = True

            cls_idx = int(classes[i])
            color = get_class_color(cls_idx)
            a = float(mask_alpha)
            overlay_region = overlay[m_unpainted]
            if overlay_region.size > 0:
                color_arr = np.array(color, dtype=np.float32)
                overlay_region = overlay_region.astype(np.float32) * (1.0 - a) + color_arr * a
                overlay[m_unpainted] = overlay_region.astype(np.uint8)

    img = overlay

    # 绘制框和标签
    for i in range(len(classes)):
        score = float(confidence[i]) if i < len(confidence) else 1.0
        if score < confidence_threshold:
            continue
        box = boxes[i]
        x1, y1, x2, y2 = box.astype(int)
        x1 = np.clip(x1, 0, W - 1); x2 = np.clip(x2, 0, W - 1)
        y1 = np.clip(y1, 0, H - 1); y2 = np.clip(y2, 0, H - 1)
        if x2 <= x1 or y2 <= y1:
            continue
        cls_idx = int(classes[i])
        color = get_class_color(cls_idx)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        name = class_names[cls_idx] if (class_names and 0 <= cls_idx < len(class_names)) else str(cls_idx)
        label = f"{name}: {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y_text = max(0, y1 - th - 4)
        cv2.rectangle(img, (x1, y_text), (x1 + tw, y_text + th + 4), color, -1)
        cv2.putText(img, label, (x1, y_text + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    if out_path:
        cv2.imwrite(out_path, img)

    return img


def parse_config():
    parser = argparse.ArgumentParser(description='arg parser')
    parser.add_argument('--dist_mode', action='store_true', default=False, help='torchrun ddp multi gpu')
    parser.add_argument('--cfg_file', type=str, default="cfgs/lightstereo/lightstereo_s_kitti.yaml", help='specify the config for eval')
    parser.add_argument('--pretrained_model', type=str, default="s-with-yolopt.pth", help='pretrained_model')
    parser.add_argument('--output_dir', type=str, default="./singleoutput", help='output directory for results')
    parser.add_argument('--disable_amp', action='store_true', help='disable automatic mixed precision')
    # 添加单张图片路径参数
    parser.add_argument('--left_img_path', type=str, default="./testdata/17l.png", help='path to left image')
    parser.add_argument('--right_img_path', type=str, default="./testdata/17r.png", help='path to right image')
    args = parser.parse_args()

    yaml_config = common_utils.config_loader(args.cfg_file)
    cfgs = EasyDict(yaml_config)
    if args.pretrained_model is not None:
        cfgs.MODEL.PRETRAINED_MODEL = args.pretrained_model

    args.run_mode = 'infer'
    return args, cfgs

tensor2SEG = tensor2SEG()

def process_image_pair(model, transform, left_path, right_path, output_dir, use_amp=True):
    global total_time
    # Create output subdirectories
    os.makedirs(os.path.join(output_dir, 'disparity'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'segmentation'), exist_ok=True)

    # Load images
    left_img = np.array(Image.open(left_path).convert('RGB'), dtype=np.float32)
    height, width, channels = left_img.shape
    right_img = np.array(Image.open(right_path).convert('RGB'), dtype=np.float32)

    # Prepare sample
    sample = {
        'left': left_img,
        'right': right_img,
    }
    sample = transform(sample)
    sample['left'] = sample['left'].unsqueeze(0)
    sample['right'] = sample['right'].unsqueeze(0)

    # Move to GPU if available and ensure float32
    for k, v in sample.items():
        if torch.is_tensor(v):
            sample[k] = v.cuda().float()  # 确保转换为float32

    # Inference
    with torch.cuda.amp.autocast(enabled=False):
        time0 = time.time()
        model_pred = model(sample)
        infer_time = time.time()-time0
        print("预测耗时：", infer_time, "秒")
        total_time += infer_time

    # Process disparity
    disp_pred = model_pred['disp_pred'].squeeze().cpu().numpy()
    img_color = disp_to_color(disp_pred, max_disp=192)
    img_color = img_color.astype('uint8')

    # Save disparity
    base_name = os.path.basename(left_path)
    name_without_ext = os.path.splitext(base_name)[0]
    disp_path = os.path.join(output_dir, 'disparity', f"{name_without_ext}_disparity.png")
    cv2.imwrite(disp_path, cv2.cvtColor(img_color, cv2.COLOR_RGB2BGR))
    print(f"视差图已保存至: {disp_path}")

    # Process segmentation
    seg_pred = model_pred['seg_pred']
    classes, confidence, boxes, masks, proto = tensor2SEG(seg_pred)

    H0, W0 = height, width
    in_h, in_w = sample['left'].shape[-2:]
    th, tw = 384, 1248

    if len(boxes) > 0:
        boxes_net = boxes.squeeze(0)
        conf_1d = confidence.squeeze(0)
        classes_1d = model_ids_to_annotation_ids(classes.squeeze(0))
        masks_3d = masks.squeeze(0)

        # 使用新的映射函数
        boxes_img = map_boxes_back_right_top_pad(boxes_net, in_h, in_w, H0, W0, th, tw)
        keep = batched_nms(boxes_img, conf_1d, classes_1d, iou_threshold=0.4)

        boxes_img = boxes_img[keep]
        conf_1d = conf_1d[keep]
        classes_1d = classes_1d[keep]
        masks_3d = masks_3d[keep]

        # 使用新的 mask 处理函数
        mask_tensor = process_mask_native_right_top_pad(proto, masks_3d, boxes_img, (H0, W0), th, tw)

        image_bgr = cv2.imread(left_path)
        seg_path = os.path.join(output_dir, 'segmentation', f"{name_without_ext}_segmentation.png")

        draw_boxes_and_masks_on_image_bgr(
            image_bgr=image_bgr,
            classes=classes_1d,
            confidence=conf_1d,
            boxes=boxes_img,
            masks=mask_tensor,
            class_names=class_names,
            confidence_threshold=0.45,
            mask_alpha=0.8,
            out_path=seg_path
        )
        print(f"分割结果已保存至: {seg_path}")
    else:
        print("未检测到任何目标")

@torch.no_grad()
def main():
    args, cfgs = parse_config()

    if args.dist_mode:
        dist.init_process_group(backend='nccl')
        local_rank = int(os.environ["LOCAL_RANK"])
        global_rank = int(os.environ["RANK"])
    else:
        local_rank = 0
        global_rank = 0

    torch.cuda.set_device(local_rank)
    seed = 0 if not args.dist_mode else dist.get_rank()
    common_utils.set_random_seed(seed=seed)

    logger = common_utils.create_logger(log_file=None, rank=local_rank)
    for key, val in vars(args).items():
        logger.info('{:16} {}'.format(key, val))
    common_utils.log_configs(cfgs, logger=logger)

    trainer = Trainer(args, cfgs, local_rank, global_rank, logger, None)
    model = trainer.model
    model.eval()

    # 确保模型参数是float32
    model = model.float()

    transform_config = cfgs.DATA_CONFIG.DATA_TRANSFORM.EVALUATING
    transform = build_transform_by_cfg(transform_config)

    # 确保输出目录存在
    os.makedirs(args.output_dir, exist_ok=True)

    # 检查输入图片是否存在
    if not os.path.exists(args.left_img_path):
        logger.error(f"左图像不存在: {args.left_img_path}")
        return
    if not os.path.exists(args.right_img_path):
        logger.error(f"右图像不存在: {args.right_img_path}")
        return

    # 处理单张图片对
    logger.info(f"处理图像对: {args.left_img_path} 和 {args.right_img_path}")
    try:
        process_image_pair(
            model,
            transform,
            args.left_img_path,
            args.right_img_path,
            args.output_dir,
            use_amp=not args.disable_amp
        )
        print(f"推理完成！结果保存在: {args.output_dir}")
    except Exception as e:
        logger.error(f"处理图像时出错: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()
