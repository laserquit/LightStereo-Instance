import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from typing import Optional, List, Tuple, Union
from PIL import Image


__all__ = [
    "SobelFilter2d",
    "quantile_normalize",
    "disparity_to_edge_map",
    "proto_to_edge_map",
    "compose_instance_masks",
]

class SobelFilter2d(nn.Module):
    def __init__(self, normalize_kernel: bool = True):
        super().__init__()
        kx = torch.tensor([[-1., 0., 1.],
                           [-2., 0., 2.],
                           [-1., 0., 1.]])
        ky = torch.tensor([[-1., -2., -1.],
                           [ 0.,  0.,  0.],
                           [ 1.,  2.,  1.]])
        if normalize_kernel:
            kx = kx / 8.0
            ky = ky / 8.0
        self.register_buffer("kx", kx.view(1, 1, 3, 3))
        self.register_buffer("ky", ky.view(1, 1, 3, 3))
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: (B,1,H,W) or (B,C,H,W)
        B, C, H, W = x.shape
        kx = self.kx.to(x)
        ky = self.ky.to(x)
        gx_list, gy_list = [], []
        for c in range(C):
            xc = x[:, c:c+1, :, :]
            gx_c = F.conv2d(xc, kx, padding=1)
            gy_c = F.conv2d(xc, ky, padding=1)
            gx_list.append(gx_c)
            gy_list.append(gy_c)
        gx = torch.stack(gx_list, dim=1).mean(dim=1)
        gy = torch.stack(gy_list, dim=1).mean(dim=1)
        mag = torch.sqrt(gx * gx + gy * gy + 1e-8)
        return gx, gy, mag

_sobel = SobelFilter2d()

def quantile_normalize(x: torch.Tensor,
                       q_low: float = 0.01,
                       q_high: float = 0.99,
                       eps: float = 1e-6) -> torch.Tensor:
    """
    对每个样本做分位数归一化到 [0,1]。
    x: (B,1,H,W)
    """
    if x.dim() != 4 or x.size(1) != 1:
        raise ValueError(f"quantile_normalize expects (B,1,H,W), got {x.shape}")
    B = x.size(0)
    flat = x.view(B, -1)
    lo = torch.quantile(flat, q_low, dim=1, keepdim=True)
    hi = torch.quantile(flat, q_high, dim=1, keepdim=True)
    # 展回 (B,1,H,W)
    lo = lo.view(B, 1, 1, 1)
    hi = hi.view(B, 1, 1, 1)
    y = (x - lo) / (hi - lo + eps)
    return y.clamp_(0.0, 1.0)

def gaussian_kernel1d(sigma: float, ksize: Optional[int] = None, device=None, dtype=None):
    if sigma <= 0:
        return None
    if ksize is None:
        ksize = int(2 * math.ceil(3 * sigma) + 1)  # 约 6σ 覆盖
    coords = torch.arange(ksize, device=device, dtype=dtype) - (ksize - 1) / 2.0
    kernel = torch.exp(-(coords**2) / (2 * sigma * sigma))
    kernel = kernel / kernel.sum()
    return kernel.view(1, 1, -1)
def gaussian_blur_2d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    # x: (B, C, H, W)
    if sigma is None or sigma <= 0:
        return x
    B, C, H, W = x.shape

    # 生成 1D 高斯核（在 x 的同 device/dtype 上）
    k1 = gaussian_kernel1d(sigma, device=x.device, dtype=x.dtype)  # (1, 1, K)
    if k1 is None:
        return x
    K = k1.size(-1)

    # 水平卷积：核形状 (1, K) → 权重 (C,1,1,K)
    weight_h = k1.view(1, 1, 1, K).expand(C, 1, 1, K).contiguous()
    x = F.conv2d(x, weight_h, padding=(0, K // 2), groups=C)

    # 垂直卷积：核形状 (K, 1) → 权重 (C,1,K,1)
    weight_v = k1.view(1, 1, K, 1).expand(C, 1, K, 1).contiguous()
    x = F.conv2d(x, weight_v, padding=(K // 2, 0), groups=C)

    return x


def _to_uint8_numpy(img01: torch.Tensor):
    """
    img01: (H,W) 或 (1,H,W) 的张量，值域应在 [0,1]
    返回 uint8 numpy (H,W)
    """
    if img01.dim() == 3 and img01.size(0) == 1:
        img01 = img01[0]
    img01 = img01.clamp(0, 1).detach().cpu().numpy()
    img255 = (img01 * 255.0 + 0.5).astype("uint8")
    return img255

def _save_gray_image(img01: torch.Tensor, path: str):
    arr = _to_uint8_numpy(img01)
    Image.fromarray(arr, mode="L").save(path)

def disparity_to_edge_map(
    disp: torch.Tensor,
    normalize: bool = True,
    return_xy: bool = False,
    visualize: bool = False,
    save_dir: Optional[str] = "./",
    filenames: Optional[List[str]] = None,
    threshold: Optional[float] = None,
    q_low: float = 0.01,
    q_high: float = 0.99,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """
    disp: (B,1,H,W) 浮点张量（可在 cuda 上）
    normalize: True -> 对梯度幅值做分位数归一化到 [0,1]
    return_xy: True -> 额外返回 (gx, gy)
    visualize: True -> 将边缘图保存到 save_dir（需要安装 pillow）
    save_dir: 目录路径；若 visualize=True 且不为空，将保存每个样本的图像
    filenames: 对应每个 batch 样本的文件名（不含扩展名）；若 None 则用索引
    threshold: 若设定（如 0.2），额外保存阈值二值图用于观察
    q_low, q_high: 分位数归一化的上下分位，默认 1%–99%
    返回：
      - 默认返回 edge（B,1,H,W）
      - 若 return_xy=True，返回 (edge, gx, gy)，三者均为 (B,1,H,W)
    """
    if not disp.is_floating_point():
        disp = disp.float()
    # 计算 Sobel
    gx, gy, mag = _sobel(disp)  # (B,1,H,W) 各张量
    # 归一化（仅用于可视化或作为下游的 [0,1] 特征）
    edge = quantile_normalize(mag, q_low=q_low, q_high=q_high) if normalize else mag
    # 可视化保存
    if visualize and save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        B = edge.size(0)
        for i in range(B):
            name = filenames[i] if (filenames is not None and i < len(filenames)) else f"{i:04d}"
            # 保存灰度边缘图
            _save_gray_image(edge[i], os.path.join(save_dir, f"{name}_sobel_edge.png"))
            # 若需要，也保存阈值二值图，帮助观察边缘响应
            if threshold is not None:
                bin_map = (edge[i] >= threshold).float()
                _save_gray_image(bin_map, os.path.join(save_dir, f"{name}_sobel_edge_bin_t{threshold:.2f}.png"))
            # 可选：保存梯度 x/y 的可视化（做对称归一到 [0,1]）
            gx_i = gx[i]
            gy_i = gy[i]
            gx01 = (gx_i - gx_i.min()) / (gx_i.max() - gx_i.min() + 1e-6)
            gy01 = (gy_i - gy_i.min()) / (gy_i.max() - gy_i.min() + 1e-6)
            _save_gray_image(gx01, os.path.join(save_dir, f"{name}_sobel_gx.png"))
            _save_gray_image(gy01, os.path.join(save_dir, f"{name}_sobel_gy.png"))
    if return_xy:
        return edge, gx, gy
    return edge


def proto_to_edge_map(p: torch.Tensor, normalize: bool = True) -> torch.Tensor:
    """
    p: (B, nm, Hp, Wp)
    返回: (B,1,Hp,Wp) —— 所有通道边缘幅值的最大响应
    说明:
      - 使用已有的 _sobel（逐通道），只取其返回的第三项 magnitude
      - 最后对 (B,1,H,W) 做分位数归一化（若 normalize=True）
    """
    # 若 p 是 logits，这里按概率提边缘更稳；若 p 已是概率可改为 prob = p.clamp(0,1)
    prob = torch.sigmoid(p)
    B, C, H, W = prob.shape

    # 逐通道求 Sobel 幅值
    mags = []
    for c in range(C):
        mag_c = _sobel(prob[:, c:c+1, :, :])[2]  # (B,1,H,W)
        mags.append(mag_c)

    # 聚合为单通道边缘图：对通道维取最大响应
    edge = torch.max(torch.cat(mags, dim=1), dim=1, keepdim=True)[0]  # (B,1,H,W)

    # 可选归一化到 [0,1]
    if normalize:
        edge = quantile_normalize(edge)  # 使用你已有的签名 (q_low, q_high, eps)
    return edge

def compose_instance_masks(p: torch.Tensor, mc: torch.Tensor) -> torch.Tensor:
    """
    p:  (B, nm, Hp, Wp)
    mc: (B, nm, N)
    returns: (B, N, Hp, Wp)
    """
    B, nm, Hp, Wp = p.shape
    _, nm2, N = mc.shape
    assert nm == nm2, f"nm mismatch: {nm} vs {nm2}"
    p_flat = p.view(B, nm, Hp * Wp)            # (B, nm, L)
    # mc: (B, nm, N) -> want (B, N, nm) for bmm
    mc_t = mc.transpose(1, 2)                  # (B, N, nm)
    # result (B, N, L) = (B, N, nm) x (B, nm, L)
    masks = torch.bmm(mc_t, p_flat)            # (B, N, L)
    masks = masks.view(B, N, Hp, Wp)           # (B, N, Hp, Wp)
    return masks