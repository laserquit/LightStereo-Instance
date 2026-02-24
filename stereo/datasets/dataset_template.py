# @Time    : 2025/6/24 
# @Author  : glyy
import os
import random
import torch.utils.data as torch_data
import torch
from .dataset_utils import stereo_trans
import cv2
import numpy as np
import time
import multiprocessing as mp

class DataVisualizer:
    """数据增强可视化工具（支持实例分割）"""

    def __init__(self, save_dir, class_names, max_samples=100, save_prob=0.1,
                 always_save_first_n=5, verbose=True):
        """
        参数:
            save_dir (str): 保存图像的目录
            class_names (list): 类别名称列表
            max_samples (int): 最大保存样本数
            save_prob (float): 保存概率 (0-1)
            always_save_first_n (int): 前N张样本必保存，便于排障
            verbose (bool): 是否打印日志
        """
        self.save_dir = save_dir
        self.class_names = class_names
        self.max_samples = int(max_samples)
        self.save_prob = float(save_prob)
        self.always_save_first_n = int(always_save_first_n)
        self.verbose = bool(verbose)
        self.counter = 0

        # 进程安全地创建目录
        try:
            is_main = (mp.current_process().name == 'MainProcess')
        except Exception:
            is_main = True
        if is_main and not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir, exist_ok=True)
        # 再次保险
        os.makedirs(self.save_dir, exist_ok=True)

        if self.verbose:
            print(f"可视化输出将保存到: {self.save_dir} | "
                  f"max_samples={self.max_samples}, save_prob={self.save_prob}, "
                  f"always_save_first_n={self.always_save_first_n}")

    def visualize_sample(self, sample, index=None):
        """
        可视化并保存样本（支持实例分割）
        参数:
            sample (dict): 数据样本，期望包含 'left' 和可选的 'seg_labels'
            index (int): 样本索引（可选）
        """
        try:
            # 终止条件
            if self.counter >= self.max_samples:
                if self.verbose and self.counter == self.max_samples:
                    print("已达到最大保存数量，停止保存。")
                return

            # 必要字段检查
            if not isinstance(sample, dict):
                if self.verbose:
                    print("可视化跳过：sample 不是字典。")
                return
            if 'left' not in sample:
                if self.verbose:
                    print("可视化跳过：sample 缺少键 'left'。")
                return

            # 保存门控：前N张必保存，之后按概率
            must_save = (self.counter < self.always_save_first_n)
            if (not must_save) and (random.random() >= self.save_prob):
                return

            # 处理图像
            left_img = self._process_image(sample['left'])
            if left_img is None:
                if self.verbose:
                    print("可视化跳过：_process_image 返回 None。")
                return

            # 绘制实例分割（若有）
            if 'seg_labels' in sample and sample['seg_labels'] is not None:
                try:
                    self._draw_segmentation(left_img, sample['seg_labels'])
                except Exception as e:
                    print(f"绘制实例失败（整体调用）: {str(e)}")

            # 生成唯一文件名（防冲突）
            ts_ns = time.time_ns()
            pid = os.getpid()
            cnt = self.counter
            idx = (index if index is not None else cnt)
            fname = f"left_{ts_ns}_{pid}_{idx}.png"
            save_path = os.path.join(self.save_dir, fname)

            # 保存与校验
            ok = cv2.imwrite(save_path, left_img)
            if not ok:
                print(f"cv2.imwrite 失败，路径: {save_path}")
            else:
                if self.verbose:
                    print(f"[保存成功] {save_path}")

            # 仅在尝试保存后计数+1（代表“保存尝试次数”）
            self.counter += 1

        except Exception as e:
            # 顶层兜底，避免静默失败
            print(f"可视化保存失败: {str(e)}")

    def _process_image(self, img):
        """处理图像数据，转换为可保存的 BGR uint8 格式"""
        out = None

        # torch.Tensor
        if isinstance(img, torch.Tensor):
            t = img.detach().cpu()
            # 反归一化（简单启发式：若区间超出 [0,1] 则按 ImageNet 反归一化）
            if t.min().item() < 0.0 or t.max().item() > 1.0:
                t = self._denormalize_tensor(t)
            # CHW -> HWC
            if t.ndim == 3 and t.shape[0] in (1, 3):
                t = t if t.shape[0] == 3 else t.expand(3, -1, -1)
                arr = t.numpy().transpose(1, 2, 0)  # HWC, RGB in [0,1]
            elif t.ndim == 2:
                arr = t.numpy()[..., None]  # H, W, 1
            else:
                arr = t.numpy()
            # 转 uint8
            if arr.dtype != np.uint8:
                arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
            # 转 BGR
            if arr.ndim == 3 and arr.shape[2] == 3:
                out = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            elif arr.ndim == 3 and arr.shape[2] == 1:
                out = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
            elif arr.ndim == 2:
                out = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
            else:
                out = arr

        # numpy.ndarray
        elif isinstance(img, np.ndarray):
            arr = img
            # 若是 CHW，转 HWC
            if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[2] not in (1, 3):
                arr = arr if arr.shape[0] != 1 else np.repeat(arr, 3, axis=0)
                arr = arr.transpose(1, 2, 0)  # HWC

            # 归一化到 uint8
            if arr.dtype != np.uint8:
                # 假设是 0..1 浮点或其他范围
                arr = (arr * 255.0).clip(0, 255).astype(np.uint8)

            # 若是单通道，转 BGR
            if arr.ndim == 2:
                out = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
            elif arr.ndim == 3 and arr.shape[2] == 1:
                out = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
            elif arr.ndim == 3 and arr.shape[2] == 3:
                # 默认视为 RGB -> 转 BGR 便于 OpenCV
                out = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            else:
                out = arr
        else:
            # 其他类型不支持
            return None

        return out

    def _denormalize_tensor(self, tensor):
        """反归一化图像张量（ImageNet 均值方差）"""
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=tensor.dtype).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=tensor.dtype).view(3, 1, 1)
        if tensor.ndim == 3 and tensor.shape[0] == 3:
            return tensor * std + mean
        elif tensor.ndim == 2:
            return tensor  # 灰度不处理
        else:
            return tensor

    def _draw_segmentation(self, image, seg_labels):
        """在图像上绘制实例分割结果(使用 bbox_norm 的归一化 xywh 计算边界框)"""
        h, w = image.shape[:2]
        drawn_image = image.copy()  # 创建副本避免覆盖

        # 将 seg_labels 统一为可迭代字典列表
        if isinstance(seg_labels, dict):
            seg_iter = [seg_labels]
        else:
            seg_iter = list(seg_labels)

        for label in seg_iter:
            try:
                # 处理多边形点
                polygon = label.get('polygon', [])
                if isinstance(polygon, torch.Tensor):
                    polygon = polygon.detach().cpu().numpy()
                polygon = np.array(polygon, dtype=np.float32)
                if polygon.size == 0:
                    continue
                polygon = polygon.reshape(-1, 2).astype(np.float32)
                if len(polygon) < 3:
                    continue  # 至少3点

                # 类别ID
                class_id = label.get('class_id', 0)
                if isinstance(class_id, torch.Tensor):
                    class_id = int(class_id.item())
                else:
                    class_id = int(class_id)

                # 使用 bbox_norm: [xc, yc, w, h], 归一化到 [0,1]
                bn = label.get('bbox_norm', None)
                if isinstance(bn, torch.Tensor):
                    bn = bn.detach().cpu().numpy().tolist()

                if bn is None:
                    # 回退：使用 polygon 的外接框
                    x1 = int(np.clip(np.min(polygon[:, 0]), 0, w - 1))
                    y1 = int(np.clip(np.min(polygon[:, 1]), 0, h - 1))
                    x2 = int(np.clip(np.max(polygon[:, 0]), 0, w - 1))
                    y2 = int(np.clip(np.max(polygon[:, 1]), 0, h - 1))
                else:
                    xc_n, yc_n, bw_n, bh_n = [float(v) for v in bn]
                    xc_n = float(np.clip(xc_n, 0.0, 1.0))
                    yc_n = float(np.clip(yc_n, 0.0, 1.0))
                    bw_n = max(0.0, float(bw_n))
                    bh_n = max(0.0, float(bh_n))

                    x1f = (xc_n - bw_n / 2.0) * w
                    y1f = (yc_n - bh_n / 2.0) * h
                    x2f = (xc_n + bw_n / 2.0) * w
                    y2f = (yc_n + bh_n / 2.0) * h

                    x1 = int(np.clip(round(x1f), 0, w - 1))
                    y1 = int(np.clip(round(y1f), 0, h - 1))
                    x2 = int(np.clip(round(x2f), 0, w - 1))
                    y2 = int(np.clip(round(y2f), 0, h - 1))

                    if x2 <= x1 or y2 <= y1:
                        x1 = int(np.clip(np.min(polygon[:, 0]), 0, w - 1))
                        y1 = int(np.clip(np.min(polygon[:, 1]), 0, h - 1))
                        x2 = int(np.clip(np.max(polygon[:, 0]), 0, w - 1))
                        y2 = int(np.clip(np.max(polygon[:, 1]), 0, h - 1))

                # 颜色
                color = self._get_color(class_id)

                # 绘制多边形轮廓与半透明填充
                poly_i32 = polygon.astype(np.int32)
                cv2.polylines(drawn_image, [poly_i32], isClosed=True, color=color, thickness=2)
                overlay = drawn_image.copy()
                cv2.fillPoly(overlay, [poly_i32], color)
                drawn_image = cv2.addWeighted(overlay, 0.3, drawn_image, 0.7, 0)

                # 绘制边界框
                cv2.rectangle(drawn_image, (x1, y1), (x2, y2), color, 2)

                # 添加标签
                class_name = self.class_names[class_id] if 0 <= class_id < len(self.class_names) else str(class_id)
                area = float(cv2.contourArea(poly_i32))
                label_text = f"{class_name} {area:.1f}px"
                text_org = (x1, max(0, y1 - 10))
                cv2.putText(drawn_image, label_text, text_org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thickness=2)

            except Exception as e:
                print(f"绘制实例失败: {str(e)}")
                continue

        # 将绘制结果复制回原图像
        image[:] = drawn_image[:]

    def _get_color(self, class_id):
        """为每个类别生成固定颜色"""
        colors = [
            (255, 0, 0),    # 红
            (0, 255, 0),    # 绿
            (0, 0, 255),    # 蓝
            (255, 255, 0),  # 黄
            (255, 0, 255),  # 紫
            (0, 255, 255),  # 青
            (255, 128, 0),  # 橙
            (128, 0, 255)   # 紫红
        ]
        return colors[int(class_id) % len(colors)]





def build_transform_by_cfg(transform_config):
    transform_compose = []
    for cur_cfg in transform_config:
        cur_augmentor = getattr(stereo_trans, cur_cfg.NAME)(config=cur_cfg)
        transform_compose.append(cur_augmentor)
    return stereo_trans.Compose(transform_compose)


class DatasetTemplate(torch_data.Dataset):
    def __init__(self, data_info, data_cfg, mode):
        super().__init__()
        self.data_info = data_info
        self.data_cfg = data_cfg
        self.mode = mode
        self.root = self.data_info.DATA_PATH

        self.split_file = self.data_info.DATA_SPLIT[self.mode.upper()]
        self.data_list = []
        if os.path.exists(self.split_file):
            with open(self.split_file, 'r') as fp:
                self.data_list.extend([x.strip().split(' ') for x in fp.readlines()])

        transform_config = self.data_cfg.DATA_TRANSFORM[self.mode.upper()]
        self.transform = build_transform_by_cfg(transform_config)

        
    # visualizer = DataVisualizer(
    #     save_dir="visualization",
    #     class_names=["bus", "car", "trunk"], 
    #     max_samples=500,
    #     save_prob=0.8
    # )

    def __len__(self):
        return len(self.data_list)


def get_size(base_size, w_range, h_range, random_type):
    if random_type == 'range':
        w = random.randint(int(w_range[0] * base_size[1]), int(w_range[1] * base_size[1]))
        h = random.randint(int(h_range[0] * base_size[0]), int(h_range[1] * base_size[0]))
    elif random_type == 'choice':
        w = random.choice(w_range) if isinstance(w_range, list) else w_range
        h = random.choice(h_range) if isinstance(h_range, list) else h_range
    else:
        raise NotImplementedError
    return int(h), int(w)



#由于每个图片的标签数量不一样，所以自定义了collate函数
def custom_collate(data_list, concat_dataset, batch_uniform=False,
                   random_type=None, h_range=None, w_range=None):
    # 处理batch_uniform逻辑（保持原有功能）
    if batch_uniform:
        for each_dataset in concat_dataset.datasets:
            for cur_t in each_dataset.transform.transforms:
                if type(cur_t).__name__ == 'RandomCrop':
                    base_size = cur_t.base_size
                    cur_t.crop_size = get_size(base_size, w_range, h_range, random_type)
                    break

    # 分离可堆叠和不可堆叠的字段
    collated_batch = {
        # 可堆叠的字段（图像/视差图等）
        'left': torch.stack([x['left'] for x in data_list]),
        'right': torch.stack([x['right'] for x in data_list]),
        'disp': torch.stack([x['disp'] for x in data_list]),
        
        # 保持列表形式的字段（实例分割标签）
        'seg_labels': [x.get('seg_labels', []) for x in data_list],
        
        # 其他元数据
        'index': torch.tensor([x['index'] for x in data_list]),
        'name': [x['name'] for x in data_list]
    }

    # 特殊处理pos字段（如果存在）
    if 'pos' in data_list[0]:
        collated_batch['pos'] = torch.stack([x['pos'] for x in data_list])

    return collated_batch
