# @Time    : 2024/3/10 10:21
# @Author  : zhangchenming
import timm
import torch
import torch.nn as nn

from functools import partial
from stereo.modeling.common.basic_block_2d import BasicConv2d, BasicDeconv2d
from stereo.modeling.common.attention import LightCrossAttention

class FPNLayer(nn.Module):
    def __init__(self, chan_low, chan_high):
        super().__init__()
        self.deconv = BasicDeconv2d(chan_low, chan_high, kernel_size=4, stride=2, padding=1,
                                    norm_layer=nn.BatchNorm2d,
                                    act_layer=partial(nn.LeakyReLU, negative_slope=0.2, inplace=True))

        self.conv = BasicConv2d(chan_high * 2, chan_high, kernel_size=3, padding=1,
                                norm_layer=nn.BatchNorm2d,
                                act_layer=partial(nn.LeakyReLU, negative_slope=0.2, inplace=True))

    def forward(self, low, high):
        low = self.deconv(low)
        feat = torch.cat([high, low], 1)
        feat = self.conv(feat)
        return feat


class Backbone(nn.Module):
    def __init__(self, backbone='MobileNetv2'):
        super().__init__()
        if backbone == 'MobileNetv2':
            model = timm.create_model('mobilenetv2_100', pretrained=True, features_only=True)
            channels = [160, 96, 32, 24]
        elif backbone == 'EfficientNetv2':
            model = timm.create_model('efficientnetv2_rw_s', pretrained=True, features_only=True)
            channels = [272, 160, 64, 48]
        else:
            raise NotImplementedError

        self.conv_stem = model.conv_stem
        self.bn1 = model.bn1
        self.act1 = model.act1
        self.block0 = model.blocks[0]
        self.block1 = model.blocks[1]
        self.block2 = model.blocks[2]
        self.block3 = model.blocks[3:5]
        self.block4 = model.blocks[5]

        self.fpn_layer4 = FPNLayer(channels[0], channels[1])
        self.fpn_layer3 = FPNLayer(channels[1], channels[2])
        self.fpn_layer2 = FPNLayer(channels[2], channels[3])

        # 内部投影通道数可以调小，例如16或32，以保持轻量
        proj_channels = 32 
        # 实例1: 用P3的语义信息指导P2特征 (P3 -> P2)
        # P3通道: channels[2], P2通道: channels[3]
        self.cross_att_p2 = LightCrossAttention(channels[2], channels[3], proj_channels)
        
        # 实例2: 用P2的细节信息指导P3特征 (P2 -> P3)
        # P2通道: channels[3], P3通道: channels[2]
        self.cross_att_p3 = LightCrossAttention(channels[3], channels[2], proj_channels)

        self.out_conv = BasicConv2d(channels[3], channels[3],
                                    kernel_size=3, padding=1, padding_mode="replicate",
                                    norm_layer=nn.InstanceNorm2d)

        self.output_channels = channels[::-1]

    def forward(self, images):
        c1 = self.act1(self.bn1(self.conv_stem(images)))  # [bz, 32, H/2, W/2]
        c1 = self.block0(c1)  # [bz, 16, H/2, W/2]
        c2 = self.block1(c1)  # [bz, 24, H/4, W/4]
        c3 = self.block2(c2)  # [bz, 32, H/8, W/8]
        c4 = self.block3(c3)  # [bz, 96, H/16, W/16]
        c5 = self.block4(c4)  # [bz, 160, H/32, W/32]

        p4 = self.fpn_layer4(c5, c4)  # [bz, 96, H/16, W/16]
        p3_raw = self.fpn_layer3(p4, c3)  # [bz, 32, H/8, W/8]
        p2_raw = self.fpn_layer2(p3_raw, c2)  # [bz, 24, H/4, W/4]

        p3_attended = self.cross_att_p3(p2_raw, p3_raw)#应用交叉注意力
        p2_attended = self.cross_att_p2(p3_raw, p2_raw)

        p2 = self.out_conv(p2_attended) # 对融合后的 p2 进行最终卷积

        return [p2, p3_attended, p4, c5]
