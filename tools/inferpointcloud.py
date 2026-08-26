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
import open3d as o3d
from scipy import ndimage

sys.path.insert(0, './')

from stereo.utils import common_utils
from stereo.modeling.models.lightstereo.trainer import Trainer
from stereo.utils.disp_color import disp_to_color
from stereo.datasets.dataset_template import build_transform_by_cfg
from stereo.modeling.models.lightstereo.infer_module import crop_mask, tensor2SEG, scale_boxes, process_mask_native, remove_right_top_padding
from stereo.utils.class_schema import KITTI_INSTANCE_CLASS_NAMES, model_ids_to_annotation_ids
import time

total_time = 0
pointcloud_time = 0  # 新增：记录点云还原耗时


def crop_from_right_top_pad(arr_2d: np.ndarray, H0: int, W0: int, th: int = 384, tw: int = 1248) -> np.ndarray:
    """将 RightTopPad(顶部+右侧填充到 th*tw) 的输出裁回原图(H0*W0)。"""
    if arr_2d.ndim != 2:
        return arr_2d
    if arr_2d.shape == (H0, W0):
        return arr_2d
    pad_top = max(0, th - H0)
    # 原图区域位于: y=[pad_top, pad_top+H0), x=[0, W0)
    if arr_2d.shape[0] >= pad_top + H0 and arr_2d.shape[1] >= W0:
        return arr_2d[pad_top:pad_top + H0, 0:W0]
    return arr_2d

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
    # 添加相机参数（可选）
    parser.add_argument('--min_disp', type=float, default=3.0, help='minimum disparity threshold')
    parser.add_argument('--no_pointcloud', action='store_true', help='disable pointcloud generation')
    
    # 新增点云后处理参数
    parser.add_argument('--display_pointcloud', default=True, action='store_true', help='display pointcloud after generation')
    parser.add_argument('--display_full_pointcloud', default=True, action='store_true', help='display full-scene pointcloud for comparison')
    parser.add_argument('--remove_occluded', default=True, action='store_true', help='remove occluded points from disparity map')
    parser.add_argument('--confidence_threshold', type=float, default=0.5, help='confidence threshold for instance detection')
    
    args = parser.parse_args()

    yaml_config = common_utils.config_loader(args.cfg_file)
    cfgs = EasyDict(yaml_config)
    if args.pretrained_model is not None:
        cfgs.MODEL.PRETRAINED_MODEL = args.pretrained_model

    args.run_mode = 'infer'
    return args, cfgs

tensor2SEG = tensor2SEG()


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

def create_camera_matrix():
    """
    创建相机矩阵Q
    Q = [ 1,  0,  0,    -609.5593 ]
        [ 0,  1,  0,    -172.8540 ]
        [ 0,  0,  0,     721.5377 ]
        [ 0,  0,  1/384.381472,  0 ]
    """
    Q = np.array([
        [1.0, 0.0, 0.0, -609.5593],
        [0.0, 1.0, 0.0, -172.8540],
        [0.0, 0.0, 0.0, 721.5377],
        [0.0, 0.0, 1.0/384.381472, 0.0]
    ])
    return Q

def remove_occluded_points(disparity):
    """
    去除不可见点云
    对于立体匹配，右图中的某些点可能在左图中不可见
    """
    if torch.is_tensor(disparity):
        disparity = disparity.detach().cpu().numpy()
    
    H, W = disparity.shape
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    us_right = xx - disparity
    invalid = us_right < 0
    disparity[invalid] = np.inf
    
    return disparity


def display_pointcloud(pcd, window_name="Point Cloud"):
    """
    使用Open3D显示点云
    
    参数:
        pcd: 点云对象
        window_name: 窗口名称
    """
    if pcd is None or len(pcd.points) == 0:
        print("无法显示空点云")
        return
        
    # 创建可视化窗口
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=window_name, width=800, height=600)
    
    # 添加点云
    vis.add_geometry(pcd)
    
    # 设置渲染选项
    opt = vis.get_render_option()
    opt.background_color = np.asarray([255, 255, 255])  
    opt.point_size = 2.7
    
    # 设置相机视角
    ctr = vis.get_view_control()
    ctr.set_front([0, 0, -1])
    ctr.set_up([0, -1, 0])
    ctr.set_lookat([0, 0, 0])
    ctr.set_zoom(0.8)
    
    # 运行可视化
    vis.run()
    vis.destroy_window()

def disparity_to_pointcloud_with_color(disparity, mask, left_image, min_disp=3.0, remove_occluded=False):
    """
    使用相机矩阵Q将视差图转换为带颜色的点云，仅处理mask区域
    不进行任何过滤，保留原始点云
    
    参数:
        disparity: 视差图 (H, W)
        mask: 二值掩码，True表示需要生成点云的区域
        left_image: 原始左图像 (H, W, 3) BGR格式
        min_disp: 最小视差阈值，避免无穷远点
        remove_occluded: 是否去除不可见点
    
    返回:
        open3d.geometry.PointCloud: 带颜色的点云对象
    """
    global pointcloud_time
    start_time = time.time()
    
    # 确保输入是numpy数组
    if torch.is_tensor(disparity):
        disparity = disparity.detach().cpu().numpy()
    if torch.is_tensor(mask):
        mask = mask.detach().cpu().numpy()
    if torch.is_tensor(left_image):
        left_image = left_image.detach().cpu().numpy()
    
    H, W = disparity.shape
    
    # 如果启用去除不可见点，则先处理视差图
    if remove_occluded:
        disparity = remove_occluded_points(disparity)
    
    # 确保mask是布尔类型，并且与disparity形状一致
    mask = mask.astype(bool)
    
    # 如果mask和disparity形状不一致，调整mask大小
    if mask.shape != disparity.shape:
        mask_resized = cv2.resize(mask.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
        mask = mask_resized > 0.5
    
    # 创建坐标网格
    y_coords, x_coords = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    
    # 应用mask并过滤无效视差
    valid_disp_mask = (disparity > min_disp).astype(bool)
    valid_mask = np.logical_and(mask, valid_disp_mask)
    
    if not np.any(valid_mask):
        print("警告: 没有有效的点云数据")
        pointcloud_time += time.time() - start_time
        return None
    
    # 提取有效点的坐标和视差
    valid_y = y_coords[valid_mask]
    valid_x = x_coords[valid_mask]
    valid_disp = disparity[valid_mask]
    
    # 创建相机矩阵Q
    Q = create_camera_matrix()
    
    # 使用Q矩阵进行重投影
    # 构建齐次坐标 [x, y, disp, 1]
    points_homo = np.column_stack([valid_x, valid_y, valid_disp, np.ones_like(valid_x)])
    
    # 应用重投影矩阵: points_3d_homo = Q * points_homo.T
    points_3d_homo = Q @ points_homo.T
    
    # 转换为笛卡尔坐标 (X/W, Y/W, Z/W)
    points_3d = points_3d_homo[:3] / points_3d_homo[3]
    points_3d = points_3d.T  # 转置为 (N, 3)
    
    # 提取对应的颜色信息（从左图像中）
    colors = left_image[valid_y, valid_x]  # 形状 (N, 3) BGR
    
    # 将BGR转换为RGB
    colors_rgb = colors[:, [2, 1, 0]] / 255.0
    
    # 创建open3d点云
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points_3d)
    pcd.colors = o3d.utility.Vector3dVector(colors_rgb)
    
    pointcloud_time += time.time() - start_time
    return pcd

def save_combined_pointcloud_for_objects(disparity, masks, classes, confidence, left_image_path, output_dir, base_name, args):
    """
    为所有检测到的对象生成点云并合并保存为一个文件
    
    参数:
        disparity: 视差图
        masks: 对象掩码列表
        classes: 类别列表
        confidence: 置信度列表
        left_image_path: 左图像路径（用于提取颜色）
        output_dir: 输出目录
        base_name: 基础文件名
        args: 命令行参数
    
    返回:
        combined_pcd: 合并后的点云对象
    """
    global pointcloud_time
    start_time = time.time()
    
    # 创建点云输出目录
    pointcloud_dir = os.path.join(output_dir, 'pointclouds')
    os.makedirs(pointcloud_dir, exist_ok=True)
    
    name_without_ext = os.path.splitext(base_name)[0]
    
    # 加载左图像用于颜色提取
    left_image = cv2.imread(left_image_path)
    if left_image is None:
        print(f"错误: 无法加载左图像 {left_image_path}")
        return None
    
    all_pointclouds = []
    
    for i, (cls_idx, conf, mask) in enumerate(zip(classes, confidence, masks)):
        if conf < args.confidence_threshold:
            continue
            
        # 获取类别名称
        cls_name = class_names[int(cls_idx)] if int(cls_idx) < len(class_names) else f"class_{int(cls_idx)}"
        
        print(f"为 {cls_name} (置信度: {conf:.2f}) 生成点云...")
        
        # 确保mask和classes是numpy数组
        if torch.is_tensor(mask):
            mask = mask.detach().cpu().numpy()
        if torch.is_tensor(cls_idx):
            cls_idx = cls_idx.detach().cpu().numpy()
        
        # 生成带颜色的点云
        pcd = disparity_to_pointcloud_with_color(
            disparity=disparity,
            mask=mask,
            left_image=left_image,
            min_disp=args.min_disp,
            remove_occluded=args.remove_occluded
        )
        
        if pcd is not None and len(pcd.points) > 0:        
            all_pointclouds.append(pcd)
            print(f"为 {cls_name} 生成点云成功 (点数: {len(pcd.points)})")
        else:
            print(f"警告: 无法为 {cls_name} 生成点云")
    
    # 合并所有点云
    if all_pointclouds:
        combined_pcd = all_pointclouds[0]
        for pcd in all_pointclouds[1:]:
            combined_pcd += pcd
        
        # 保存原始合并点云
        combined_filename = f"{name_without_ext}_combined.ply"
        combined_path = os.path.join(pointcloud_dir, combined_filename)
        o3d.io.write_point_cloud(combined_path, combined_pcd)
        
        
        total_pc_time = time.time() - start_time
        print(f"合并点云已保存: {combined_path} (总点数: {len(combined_pcd.points)})")
        print(f"点云生成总耗时: {total_pc_time:.4f} 秒")
        
        # 如果启用显示，则显示点云
        if args.display_pointcloud:
            print("显示点云...")
            display_pointcloud(combined_pcd, f"Point Cloud - {base_name}")
        
        return combined_pcd
    else:
        print("没有生成任何点云")
        pointcloud_time += time.time() - start_time
        return None


def process_image_pair(model, transform, left_path, right_path, output_dir, args, use_amp=True):
    global total_time, pointcloud_time
    # Create output subdirectories
    os.makedirs(os.path.join(output_dir, 'disparity'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'segmentation'), exist_ok=True)
    if not args.no_pointcloud:
        os.makedirs(os.path.join(output_dir, 'pointclouds'), exist_ok=True)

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
    # 模型输出通常在 RightTopPad 空间(384,1248)，这里裁回原图尺寸，保证与mask/颜色图一致
    disp_pred = crop_from_right_top_pad(disp_pred, height, width, th=384, tw=1248)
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
            confidence_threshold=args.confidence_threshold,
            mask_alpha=0.8,
            out_path=seg_path
        )
        print(f"分割结果已保存至: {seg_path}")
        
        # 生成目标点云(实例级)
        if not args.no_pointcloud:
            print("开始生成目标点云...")
            
            # 确保数据类型正确
            if torch.is_tensor(classes_1d):
                classes_1d = classes_1d.detach().cpu().numpy()
            if torch.is_tensor(conf_1d):
                conf_1d = conf_1d.detach().cpu().numpy()
            
            # 重置点云计时
            pointcloud_time = 0
            
            combined_pcd = save_combined_pointcloud_for_objects(
                disparity=disp_pred,
                masks=mask_tensor,
                classes=classes_1d,
                confidence=conf_1d,
                left_image_path=left_path,  # 传入左图像路径用于颜色提取
                output_dir=output_dir,
                base_name=base_name,
                args=args
            )
            
            if combined_pcd is not None:
                print(f"点云还原总耗时: {pointcloud_time:.4f} 秒")
                print(f"生成了包含 {len(combined_pcd.points)} 个点的合并点云")

            # 生成并展示全场景点云(用于与实例级对比)
            if args.display_full_pointcloud:
                print("开始生成全场景点云(Full-scene)...")
                left_image_bgr = cv2.imread(left_path)
                if left_image_bgr is None:
                    print(f"错误: 无法加载左图像 {left_path}")
                else:
                    full_mask = np.ones((height, width), dtype=bool)
                    full_pcd = disparity_to_pointcloud_with_color(
                        disparity=disp_pred,
                        mask=full_mask,
                        left_image=left_image_bgr,
                        min_disp=args.min_disp,
                        remove_occluded=args.remove_occluded
                    )
                    if full_pcd is not None and len(full_pcd.points) > 0:
                        pointcloud_dir = os.path.join(output_dir, 'pointclouds')
                        os.makedirs(pointcloud_dir, exist_ok=True)
                        full_filename = f"{name_without_ext}_full.ply"
                        full_path = os.path.join(pointcloud_dir, full_filename)
                        o3d.io.write_point_cloud(full_path, full_pcd)
                        print(f"全场景点云已保存: {full_path} (点数: {len(full_pcd.points)})")
                        if args.display_pointcloud:
                            print("显示全场景点云(关闭窗口继续)...")
                            display_pointcloud(full_pcd, f"Full-scene Point Cloud - {base_name}")
                    else:
                        print("警告: 无法生成全场景点云")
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
            args,
            use_amp=not args.disable_amp
        )
        print(f"推理完成！结果保存在: {args.output_dir}")
        print(f"总推理耗时: {total_time:.4f} 秒")
        print(f"总点云还原耗时: {pointcloud_time:.4f} 秒")
    except Exception as e:
        logger.error(f"处理图像时出错: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()
