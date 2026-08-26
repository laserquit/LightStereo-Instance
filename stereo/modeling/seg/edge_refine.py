import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Any, Union

from stereo.modeling.common.edge_utils import (
    disparity_to_edge_map,
    proto_to_edge_map,
    quantile_normalize,
    gaussian_kernel1d,
    gaussian_blur_2d,
    SobelFilter2d,
)

__all__ = ["EdgeGuidedProtoRefiner", "EdgeAlignLossProto", "EdgeAlignLossInstance"]

class EdgeGuidedProtoRefiner(nn.Module):
    """
    在原型空间 p 上进行更“可控、更强”的边缘引导细化。
    输入:
      - p: (B, nm, Hp, Wp)
      - edge_map: (B,1,H*,W*) 几何边缘（任意分辨率，会对齐）
      - （可选）下游用于损失的 seg_logits 提供给 boundary_align_loss 使用
    主要增强点:
      - guidance_gain: 放大门控引导强度
      - delta_scale: 放大残差修正强度
      - edge_band_sigma: 对 edge_map 做高斯平滑，形成“软带状”边缘，容忍轻微偏差
      - edge_norm: 对 edge_map 做 minmax/分位数归一化，保证数值稳态
      - gate_temperature: 对 gate 进行“温度锐化”，<1 更锐利
      - detach_edge: 阻断从分割支路回传到几何/立体边缘的梯度（默认 True）
      - boundary_align_loss: 可选的边界一致性损失（Dice/L1）方便在训练中加权使用
    """
    def __init__(
        self,
        nm: int,
        mid: int = 64,
        dilations=(1, 2, 3),
        guidance_gain: float = 2,#门控强度，边缘引导强度
        delta_scale: float = 1.0,
        edge_band_sigma: float = 1.0,#设置为1时边缘形成条带区域
        edge_norm: str = "minmax",      # "none" | "minmax" | "qnorm"
        gate_temperature: float = 0.9,  # <1 变锐，>1 变钝
        detach_edge: bool = True,
    ):
        super().__init__()
        self.nm = nm
        self.guidance_gain = guidance_gain
        self.delta_scale = delta_scale
        self.edge_band_sigma = edge_band_sigma
        self.edge_norm = edge_norm
        self.gate_temperature = gate_temperature
        self.detach_edge = detach_edge
        # 边缘编码为门控
        self.edge_enc = nn.Sequential(
            nn.Conv2d(1, mid, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, nm, 3, padding=1),
            nn.Sigmoid(),  # gate in [0,1]
        )
        # 融合分支（多膨胀率）
        blocks = []
        in_ch = nm + nm  # concat(gated_p, p)
        for d in dilations:
            blocks += [
                nn.Conv2d(in_ch, mid, 3, padding=d, dilation=d),
                nn.ReLU(inplace=True),
            ]
            in_ch = mid
        blocks += [nn.Conv2d(mid, nm, 1)]
        self.fuse = nn.Sequential(*blocks)
        # Start as an exact identity mapping so the randomly initialized SSEG
        # branch cannot destroy pretrained segmentation prototypes.
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.zeros_(self.fuse[-1].bias)
        # 工具
        self._sobel = SobelFilter2d()
    def _preprocess_edge(self, edge_map: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
        # 对齐分辨率
        if edge_map.shape[-2:] != target_hw:
            edge_map = F.interpolate(edge_map, size=target_hw, mode="bilinear", align_corners=False)
        # 可选：阻断梯度回流到立体/几何分支
        if self.detach_edge:
            edge_map = edge_map.detach()
        # 可选：归一化
        if self.edge_norm == "minmax":
            B = edge_map.size(0)
            flat = edge_map.view(B, -1)
            mn = flat.min(dim=1, keepdim=True)[0].view(B,1,1,1)
            mx = flat.max(dim=1, keepdim=True)[0].view(B,1,1,1)
            edge_map = (edge_map - mn) / (mx - mn + 1e-6)
            edge_map = edge_map.clamp_(0, 1)
        elif self.edge_norm == "qnorm":
            edge_map = quantile_normalize(edge_map)
        # 可选：形成“带状”软边缘（高斯模糊）
        if self.edge_band_sigma and self.edge_band_sigma > 0:
            edge_map = gaussian_blur_2d(edge_map, self.edge_band_sigma)
            edge_map = edge_map.clamp(0, 1)
        return edge_map
    @staticmethod
    def _sharpen01(x: torch.Tensor, temperature: float) -> torch.Tensor:
        # 对 [0,1] 概率进行“温度缩放”的锐化/钝化
        if temperature == 1.0:
            return x
        x = x.clamp(1e-6, 1 - 1e-6)
        return torch.sigmoid(torch.logit(x) / temperature)
    def forward(
        self,
        p: torch.Tensor,
        edge_map: torch.Tensor,
        return_aux: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
        """
        返回:
          - 默认: p_refined
          - 若 return_aux=True: (p_refined, aux_dict) 便于可视化/调试
        """
        B, C, Hp, Wp = p.shape
        edge = self._preprocess_edge(edge_map, (Hp, Wp))  # (B,1,Hp,Wp)
        # 编码为 gate 并可选锐化
        gate = self.edge_enc(edge)                       # (B,nm,Hp,Wp), [0,1]
        gate = self._sharpen01(gate, self.gate_temperature)
        # 更强的门控引导
        gated_p = p * (1.0 + self.guidance_gain * gate)  # guidance_gain>1 → 增强更大
        # 融合与残差
        x = torch.cat([gated_p, p], dim=1)               # (B,2*nm,Hp,Wp)
        delta = self.fuse(x)                              # (B,nm,Hp,Wp)
        p_refined = p + self.delta_scale * delta
        if not return_aux:
            return p_refined
        aux = {
            "edge_preproc": edge,     # 软带状、归一化后的边缘
            "gate": gate,             # 门控图
            "gated_p": gated_p,       # 放大后的 p
            "delta": delta,           # 残差
        }
        return p_refined, aux
    

class EdgeAlignLossProto(nn.Module):
    """
    默认: dice + L1，并对边缘位置加权。
    """
    def __init__(self, mode: str = "dice+l1", alpha: float = 2.0, smooth: float = 1e-6):
        super().__init__()
        self.mode = mode
        self.alpha = alpha
        self.smooth = smooth

    def forward(self, p: torch.Tensor, disp_edge: torch.Tensor) -> torch.Tensor:
        # seg 边缘（来自原型聚合）
        p_edge = proto_to_edge_map(p, normalize=True)         # (B,1,Hp,Wp)
        if disp_edge.shape[-2:] != p_edge.shape[-2:]:
            disp_edge = F.interpolate(disp_edge, size=p_edge.shape[-2:], mode="bilinear", align_corners=False)
        e = quantile_normalize(disp_edge)

        w = 1.0 + self.alpha * e  # 边缘权重
        losses = []

        if "dice" in self.mode:
            p_ = p_edge
            t_ = e
            inter = (p_ * t_ * w).sum(dim=(1, 2, 3))
            denom = (p_ * p_ * w).sum(dim=(1, 2, 3)) + (t_ * t_ * w).sum(dim=(1, 2, 3)) + self.smooth
            dice = 1.0 - (2 * inter + self.smooth) / denom
            losses.append(dice.mean())

        if "l1" in self.mode:
            l1 = (w * (p_edge - e).abs()).mean()
            losses.append(l1)

        return sum(losses) if len(losses) > 1 else losses[0]


class EdgeAlignLossInstance(nn.Module):
    """Supervise instance boundaries and use disparity edges only as weights.

    A disparity map contains object-internal depth discontinuities and background
    edges, so it is not a valid segmentation target by itself.  Ground-truth mask
    boundaries define *where* an instance must end; aligned disparity edges only
    increase the penalty near geometrically informative locations.
    """

    def __init__(self, mode: str = "dice+l1", alpha: float = 2.0, smooth: float = 1e-6):
        super().__init__()
        self.mode = mode
        self.alpha = alpha
        self.smooth = smooth
        self.sobel = SobelFilter2d()

    @staticmethod
    def _crop_to_boxes(values: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
        count, height, width = values.shape
        rows = torch.arange(height, device=values.device, dtype=boxes.dtype)[None, :, None]
        cols = torch.arange(width, device=values.device, dtype=boxes.dtype)[None, None, :]
        x1, y1, x2, y2 = boxes.unbind(dim=1)
        valid = (
            (cols >= x1[:, None, None])
            & (cols < x2[:, None, None])
            & (rows >= y1[:, None, None])
            & (rows < y2[:, None, None])
        )
        return values * valid.to(values.dtype)

    def forward(
        self,
        mask_logits: torch.Tensor,
        gt_masks: torch.Tensor,
        disparity_edge: torch.Tensor,
        boxes: torch.Tensor,
    ) -> torch.Tensor:
        if mask_logits.numel() == 0:
            return mask_logits.sum()
        count, height, width = mask_logits.shape
        if gt_masks.shape != mask_logits.shape:
            raise ValueError(
                f"gt_masks must match mask_logits, got {tuple(gt_masks.shape)} "
                f"and {tuple(mask_logits.shape)}"
            )
        probabilities = mask_logits.sigmoid().unsqueeze(1)
        predicted_edge = self.sobel(probabilities)[2].squeeze(1)
        predicted_edge = predicted_edge / predicted_edge.flatten(1).amax(dim=1).clamp_min(self.smooth)[:, None, None]

        target_edge = self.sobel(gt_masks.float().unsqueeze(1))[2].squeeze(1)
        target_edge = target_edge / target_edge.flatten(1).amax(dim=1).clamp_min(self.smooth)[:, None, None]

        geometry_edge = F.interpolate(
            disparity_edge,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        ).expand(count, -1, -1, -1).squeeze(1)
        predicted_edge = self._crop_to_boxes(predicted_edge, boxes)
        target_edge = self._crop_to_boxes(target_edge, boxes)
        geometry_edge = self._crop_to_boxes(geometry_edge, boxes)
        valid = self._crop_to_boxes(torch.ones_like(predicted_edge), boxes)
        weights = 1.0 + self.alpha * geometry_edge

        losses = torch.zeros(count, device=mask_logits.device, dtype=mask_logits.dtype)
        if "dice" in self.mode:
            intersection = (predicted_edge * target_edge * weights).sum(dim=(1, 2))
            denominator = (
                (predicted_edge.square() * weights).sum(dim=(1, 2))
                + (target_edge.square() * weights).sum(dim=(1, 2))
            )
            losses = losses + 1.0 - (2.0 * intersection + self.smooth) / (denominator + self.smooth)
        if "l1" in self.mode:
            weighted_valid = weights * valid
            l1 = (weighted_valid * (predicted_edge - target_edge).abs()).sum(dim=(1, 2))
            l1 = l1 / weighted_valid.sum(dim=(1, 2)).clamp_min(self.smooth)
            losses = losses + l1
        return losses.sum()
