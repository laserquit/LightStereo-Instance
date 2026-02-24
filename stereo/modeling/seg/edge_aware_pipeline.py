import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Union
from stereo.modeling.common.edge_utils import disparity_to_edge_map
from stereo.modeling.seg.edge_refine import EdgeGuidedProtoRefiner, EdgeAlignLossProto
import time
__all__ = ["EdgeAwareSegPost"]
def _parse_segment_output(seg_out: Union[Tuple, list]):
    """
    兼容两种返回：
    1) 训练态: (x, mc, p)
    2) 推理态(export=False): (fused, (x_raw, mc, p))
    返回统一dict:
      {
        "mode": "train" | "infer",
        "p": p,
        "mc": mc,
        "x": x 或 x_raw,
        "fused": fused 或 None,
        "raw": x_raw 或 None
      }
    """
    # 训练态：长度为3的元组
    if isinstance(seg_out, (tuple, list)) and len(seg_out) == 3 and not isinstance(seg_out[1], (tuple, list)):
        x, mc, p = seg_out
        return {"mode": "train", "p": p, "mc": mc, "x": x, "fused": None, "raw": None}
    # 推理态（export=False）：(fused, (x_raw, mc, p))
    assert isinstance(seg_out, (tuple, list)) and len(seg_out) == 2, \
        "Unexpected Segment output format. Expected (x, mc, p) or (fused, (x_raw, mc, p))."
    fused, tail = seg_out
    assert isinstance(tail, (tuple, list)) and len(tail) == 3, \
        "In infer mode, expected second element to be (x_raw, mc, p)."
    x_raw, mc, p = tail
    return {"mode": "infer", "p": p, "mc": mc, "x": None, "fused": fused, "raw": x_raw}
class EdgeAwareSegPost(nn.Module):
    """
    原型空间边缘细化 + 边缘对齐损失（训练可选）。
    用法：
      post = EdgeAwareSegPost(nm=32, lambda_edge=1.0, mid=64)
      outputs, loss_dict = post(seg_head_outputs, disparity_map, training=self.training)
    """
    def __init__(self, nm: int, lambda_edge: float = 1.0, mid: int = 64, dilations=(1, 2), loss_mode="dice+l1", alpha=2.0):
        super().__init__()
        self.nm = nm
        self.lambda_edge = lambda_edge
        self.refiner = EdgeGuidedProtoRefiner(nm=nm, mid=mid, dilations=dilations)
        self.edge_loss = EdgeAlignLossProto(mode=loss_mode, alpha=alpha)
    @torch.no_grad()
    def _make_disp_edge(self, disparity_map: torch.Tensor) -> torch.Tensor:
        # disparity_map: (B,1,H,W)
        return disparity_to_edge_map(disparity_map.detach(), normalize=True)
    def forward(self, seg_out: Union[Tuple, list], disparity_map: torch.Tensor, training: bool = True):

        parsed = _parse_segment_output(seg_out)
        p = parsed["p"]                       # (B, nm, Hp, Wp)
        #time0=time.time()
        disp_edge = self._make_disp_edge(disparity_map)  # (B,1,H,W)
        #print(time.time()-time0)
        # 细化原型
        p_refined = self.refiner(p, disp_edge)
        loss_dict = {}
        if training and self.lambda_edge > 0.0:
            loss_e = self.edge_loss(p_refined, disp_edge)
            loss_dict["loss_edge_proto"] = loss_e * self.lambda_edge
        # 按原格式回传（仅替换 p -> p_refined）
        if parsed["mode"] == "train":
            return (parsed["x"], parsed["mc"], p_refined), loss_dict
        else:
            fused, x_raw, mc = parsed["fused"], parsed["raw"], parsed["mc"]
            return (fused, (x_raw, mc, p_refined)), loss_dict