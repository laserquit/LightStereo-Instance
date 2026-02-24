import torch
import torch.nn as nn
import torch.nn.functional as F
import time
from collections import defaultdict

class ModuleTimer:
    def __init__(self):
        self.module_times = defaultdict(list)
        self.enabled = False
        
    def record_time(self, module_name, elapsed_time):
        if self.enabled:
            self.module_times[module_name].append(elapsed_time)
        
    def get_avg_times(self):
        return {name: sum(times)/len(times) for name, times in self.module_times.items()}
        
    def reset(self):
        self.module_times.clear()
        
    def enable(self):
        self.enabled = True
        
    def disable(self):
        self.enabled = False

from stereo.modeling.common.basic_block_2d import BasicConv2d, BasicDeconv2d
from stereo.modeling.cost_volume.cost_volume import correlation_volume
from stereo.modeling.disp_pred.disp_regression import disparity_regression
from stereo.modeling.disp_refinement.disp_refinement import context_upsample
from stereo.modeling.seg.edge_aware_pipeline import EdgeAwareSegPost

from .backbone import Backbone, FPNLayer
from .aggregation import Aggregation
from .segment import Head
from .loss import SegmentationLoss,prepare_seg_batch




class LightStereo(nn.Module):
    def __init__(self, cfgs):
        super().__init__()
        self.max_disp = cfgs.MAX_DISP
        self.left_att = cfgs.LEFT_ATT

        # backbobe
        self.backbone = Backbone(cfgs.get('BACKCONE', 'MobileNetv2'))
        #投影，适配neck——head
        self.proj_p3 = nn.Conv2d(32, 128, kernel_size=1)  # Map p3 from 32 to 128
        self.proj_p4 = nn.Conv2d(96, 128, kernel_size=1)  # Map p4 from 96 to 128
        self.proj_p5 = nn.Conv2d(160, 256, kernel_size=1) # Map c5 from 160 to 256
        
        # detection head
        self.head = Head(in_ch_l4 = 128,in_ch_l6 = 128,in_ch_l10 = 256 , nc=6)  # MobileNetv2输出的通道数: [p2, p3, p4, c5]:[24, 32, 96, 160] 

        # state_dict = self.head.state_dict()
        # for key in state_dict.keys():
        #     print(key)

        # aggregation
        self.cost_agg = Aggregation(in_channels=48,
                                    left_att=self.left_att,
                                    blocks=cfgs.AGGREGATION_BLOCKS,
                                    expanse_ratio=cfgs.EXPANSE_RATIO,
                                    backbone_channels=self.backbone.output_channels)

        # disp refine
        self.refine_1 = nn.Sequential(
            BasicConv2d(self.backbone.output_channels[0], 24, kernel_size=3, stride=1, padding=1,
                        norm_layer=nn.InstanceNorm2d, act_layer=nn.LeakyReLU),
            BasicConv2d(24, 24, kernel_size=3, stride=1, padding=1,
                        norm_layer=nn.InstanceNorm2d, act_layer=nn.ReLU))

        self.stem_2 = nn.Sequential(
            BasicConv2d(3, 16, kernel_size=3, stride=2, padding=1,
                        norm_layer=nn.BatchNorm2d, act_layer=nn.LeakyReLU),
            BasicConv2d(16, 16, kernel_size=3, stride=1, padding=1,
                        norm_layer=nn.BatchNorm2d, act_layer=nn.ReLU))
        self.refine_2 = FPNLayer(24, 16)

        self.refine_3 = BasicDeconv2d(16, 9, kernel_size=4, stride=2, padding=1)
        self.seg_post = EdgeAwareSegPost(nm=32, lambda_edge=1.0, mid=64, dilations=(1,2), loss_mode="dice+l1", alpha=2.0)
        #loss
        self.seg_loss_function=SegmentationLoss()

        self.uncertainty_loss = MultiTaskUncertaintyLoss(num_tasks=3)


    def forward(self, data):
        if not hasattr(self, 'timer'):
            self.timer = ModuleTimer()
            
        image1 = data['left']
        image2 = data['right']

        # 记录backbone时间
        if self.timer.enabled:
            torch.cuda.synchronize()
            t_start = time.perf_counter()
        features_left = self.backbone(image1)
        features_right = self.backbone(image2)
        if self.timer.enabled:
            torch.cuda.synchronize()
            self.timer.record_time('backbone', time.perf_counter() - t_start)

        p3 = features_left[1]  # channel 32
        p4 = features_left[2]  # channel 96
        c5 = features_left[3]  # channel 160

        # 记录projection时间
        if self.timer.enabled:
            torch.cuda.synchronize()
            t_start = time.perf_counter()
        p3_proj = self.proj_p3(features_left[1])  # 32 -> 128
        p4_proj = self.proj_p4(features_left[2])  # 96 -> 128
        p5_proj = self.proj_p5(features_left[3])  # 160 -> 256
        if self.timer.enabled:
            torch.cuda.synchronize()
            self.timer.record_time('projection', time.perf_counter() - t_start)

        # 记录head时间
        if self.timer.enabled:
            torch.cuda.synchronize()
            t_start = time.perf_counter()
        seg_pred = self.head(p3_proj, p4_proj, p5_proj)
        if self.timer.enabled:
            torch.cuda.synchronize()
            self.timer.record_time('head', time.perf_counter() - t_start)
        #print("seg time",(time.time()-time0)*1000,"ms")
        #seg_pred = self.head(features_left[1], features_left[2], features_left[3])  # p3, p4, c5


        # 记录cost volume生成时间
        if self.timer.enabled:
            torch.cuda.synchronize()
            t_start = time.perf_counter()
        gwc_volume = correlation_volume(features_left[0], features_right[0], self.max_disp // 4)
        if self.timer.enabled:
            torch.cuda.synchronize()
            self.timer.record_time('cost_volume', time.perf_counter() - t_start)

        # 记录cost aggregation时间
        if self.timer.enabled:
            torch.cuda.synchronize()
            t_start = time.perf_counter()
        encoding_volume = self.cost_agg(gwc_volume, features_left)  # [bz, 1, max_disp/4, H/4, W/4]
        squeezed_encoding = encoding_volume[0].reshape(encoding_volume[0].size(0), -1, encoding_volume[0].size(2), encoding_volume[0].size(3))
        if self.timer.enabled:
            torch.cuda.synchronize()
            self.timer.record_time('cost_aggregation', time.perf_counter() - t_start)

        # 记录disparity estimation时间
        if self.timer.enabled:
            torch.cuda.synchronize()
            t_start = time.perf_counter()
        prob = F.softmax(squeezed_encoding, dim=1)
        init_disp = disparity_regression(prob, self.max_disp // 4)  # [bz, 1, H/4, W/4]
        if self.timer.enabled:
            torch.cuda.synchronize()
            self.timer.record_time('disparity_estimation', time.perf_counter() - t_start)

        # 记录refinement时间
        if self.timer.enabled:
            torch.cuda.synchronize()
            t_start = time.perf_counter()
        xspx = self.refine_1(features_left[0])
        xspx = self.refine_2(xspx, self.stem_2(image1))
        xspx = self.refine_3(xspx)
        spx_pred = F.softmax(xspx, 1)  # [bz, 9, H, W]
        disp_pred = context_upsample(init_disp * 4., spx_pred.float()).unsqueeze(1)  # [bz, 1, H, W]
        if self.timer.enabled:
            torch.cuda.synchronize()
            self.timer.record_time('refinement', time.perf_counter() - t_start)
        seg_pred, loss_edge_dict = self.seg_post(seg_pred, disp_pred, training=self.training)
        result = {'disp_pred': disp_pred, 'seg_pred': seg_pred}

        if self.training:
            disp_4 = F.interpolate(init_disp, image1.shape[2:], mode='bilinear', align_corners=False)
            disp_4 *= 4
            result['disp_4'] = disp_4
            if loss_edge_dict is not None and 'loss_edge_proto' in loss_edge_dict:
                # 保证放入 tensor（已是 tensor）；也可以转成 scalar later
                result['loss_edge_proto'] = loss_edge_dict['loss_edge_proto']
            else:
                # 放入 0 张量，device 与 disp_pred 一致，便于 later += 操作
                result['loss_edge_proto'] = torch.tensor(0.0, device=disp_pred.device, dtype=disp_pred.dtype)
        #print("infer time:",(time.time()-time0)*1000,"ms")

        return result


    def get_loss(self, model_pred, input_data):
        # 立体匹配损失部分
        disp_gt = input_data["disp"]  # [bz, h, w]
        disp_gt = disp_gt.unsqueeze(1)  # [bz, 1, h, w]
        mask = (disp_gt < self.max_disp) & (disp_gt > 0)  # [bz, 1, h, w]

        disp_pred = model_pred['disp_pred']
        stereo_loss = 1.0 * F.smooth_l1_loss(disp_pred[mask], disp_gt[mask], reduction='mean')

        if 'disp_4' in model_pred:
            disp_4 = model_pred['disp_4']
            stereo_loss += 0.3 * F.smooth_l1_loss(disp_4[mask], disp_gt[mask], reduction='mean')

        # 初始化目标检测损失
        seg_loss = 0
        seg_loss_info = {}

        #total_loss = stereo_loss#测试
        
        # 目标检测损失部分
        seg_pred = model_pred['seg_pred']
        targets = input_data["seg_labels"]  # 目标检测标签字典
        #print("输入格式",targets)
        seg_batch_input=prepare_seg_batch(targets)
        #print("batch格式",seg_batch_input)

        seg_loss, seg_loss_components = self.seg_loss_function(seg_pred, seg_batch_input)
        # print(f"SEGMENT Loss: {seg_loss}")
        # print(f"Box/Seg/Cls/DFL Loss: {seg_loss_components}")
        # print(f"stereo loss:{stereo_loss}")


        edge_loss = model_pred.get('loss_edge_proto', None)
        #edge_loss = None

        #print(f"edge loss:{edge_loss}")

        if edge_loss is None:
            # 如果没有提供，设置为0
            edge_loss = torch.tensor(0.0, device=disp_pred.device, dtype=disp_pred.dtype)

        #total_loss = self.uncertainty_loss([stereo_loss,seg_loss,edge_loss])

        total_loss = seg_loss + stereo_loss + edge_loss

        #print(f"total loss:{total_loss}")

        
        # 记录损失信息
        loss_info = {
            'scalar/train/loss_disp': stereo_loss.item(),
            'scalar/train/loss_det': seg_loss.item(),
            'scalar/train/loss_edge': edge_loss.item(),
            'scalar/train/total_loss': total_loss.item()
        }
        loss_info.update(seg_loss_info)
        
        return total_loss, loss_info
    
class MultiTaskUncertaintyLoss(nn.Module):
    def __init__(self, num_tasks):
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(num_tasks))#随梯度更新
        
    def forward(self, losses):
        """
        losses: 各任务损失张量列表 [loss1, loss2, ...]
        返回: 加权后的总损失
        """
        total_loss = 0
        for i, loss in enumerate(losses):
            precision = torch.exp(-self.log_vars[i])
            total_loss += precision * loss + self.log_vars[i]
        return total_loss
