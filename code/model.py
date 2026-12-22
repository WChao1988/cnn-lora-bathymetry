"""Multi-scale CNN backbone and convolutional LoRA branches.

Architecture follows the student's SimpleMultiScaleCNN (same layer shapes so the
paper's architecture figures remain valid): 3x3 stem to 128 channels, parallel
3x3 / 9x9 branches to 256 each, concat 512, two 1x1 compressions (256, 128),
1x1 output. LoRA adapts the five hidden convolutions, never the output layer.
"""
import math

import torch
import torch.nn as nn


class LoRAConv2d(nn.Module):
    def __init__(self, original_conv, rank, alpha, dropout_p=0.0):
        super().__init__()
        self.original_conv = original_conv
        self.rank = int(rank)
        self.scale = float(alpha) / self.rank
        for p in self.original_conv.parameters():
            p.requires_grad = False
        self.lora_dropout = nn.Dropout(dropout_p) if dropout_p > 0 else nn.Identity()
        self.lora_A = nn.Conv2d(
            original_conv.in_channels, self.rank,
            kernel_size=original_conv.kernel_size, stride=original_conv.stride,
            padding=original_conv.padding, dilation=original_conv.dilation,
            groups=original_conv.groups, bias=False,
            padding_mode=original_conv.padding_mode)
        self.lora_B = nn.Conv2d(self.rank, original_conv.out_channels, kernel_size=1, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        return self.original_conv(x) + self.scale * self.lora_B(self.lora_A(self.lora_dropout(x)))


class MultiScaleCNN(nn.Module):
    def __init__(self, in_channels=6):
        super().__init__()
        self.conv_init = nn.Conv2d(in_channels, 128, 3, padding=1)
        self.conv_macro = nn.Conv2d(128, 256, 3, padding=1)
        self.relu_macro = nn.ReLU()
        self.conv_wide = nn.Conv2d(128, 256, 9, padding=4)
        self.relu_wide = nn.ReLU()
        self.conv_compress1 = nn.Conv2d(512, 256, 1)
        self.relu_compress1 = nn.ReLU()
        self.conv_compress2 = nn.Conv2d(256, 128, 1)
        self.relu_compress2 = nn.ReLU()
        self.conv_out = nn.Conv2d(128, 1, 1)

    def inject_lora(self, rank, alpha, dropout_p=0.03, include_compress=True, compress_scale=1.0):
        for p in self.parameters():
            p.requires_grad = False
        self.conv_init = LoRAConv2d(self.conv_init, rank, alpha, dropout_p)
        self.conv_macro = LoRAConv2d(self.conv_macro, rank, alpha, dropout_p)
        self.conv_wide = LoRAConv2d(self.conv_wide, rank, alpha, dropout_p)
        if include_compress:
            rc = max(4, rank // 2)
            self.conv_compress1 = LoRAConv2d(self.conv_compress1, rc, rc * compress_scale, dropout_p)
            self.conv_compress2 = LoRAConv2d(self.conv_compress2, rc, rc * compress_scale, dropout_p)

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(0)
        x0 = self.conv_init(x)
        feat = torch.cat([self.relu_macro(self.conv_macro(x0)),
                          self.relu_wide(self.conv_wide(x0))], dim=1)
        feat = self.relu_compress1(self.conv_compress1(feat))
        feat = self.relu_compress2(self.conv_compress2(feat))
        return self.conv_out(feat).squeeze(1)


def lora_state_dict(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            if "lora_A" in k or "lora_B" in k}


def load_lora_state_dict(model, state):
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected, unexpected
    assert all("lora_" not in k for k in missing), missing


def masked_mse(pred, target, mask):
    return ((pred[mask] - target[mask]) ** 2).mean()


def count_lora_params(model):
    return sum(p.numel() for n, p in model.named_parameters() if p.requires_grad)