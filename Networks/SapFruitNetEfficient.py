# -*- coding: utf-8 -*-
"""SapFruitNetEfficient model variants."""
from functools import partial

import torch
import torch.nn as nn

from Networks import ALTGVT
from Networks.EfficientModules import MLPOnlyBlock, PConvBlock

# Keep the original factory so train.py can safely route Trainer's existing
# alt_gvt_large_eff call to this module without creating a recursion loop.
_LARGE_EFF_FACTORY = ALTGVT.alt_gvt_large_eff

# Stage 2 contains nine global-attention blocks. Keep three evenly spaced
# anchors and replace the remaining six with cheaper token mixers.
DEFAULT_GLOBAL_ATTENTION_ANCHORS = frozenset({3, 9, 15})
GLOBAL_ATTENTION_ANCHORS = DEFAULT_GLOBAL_ATTENTION_ANCHORS


def _can_copy_mlp(target, source):
    target_state = target.state_dict()
    return all(key in target_state and target_state[key].shape == value.shape
               for key, value in source.items())


class CompactRegression(nn.Module):
    """Variable-width version of the original multi-scale density head.

    The original head uses 256-wide fused feature maps and a 384-wide residual
    branch. Reducing those widths preserves its topology while lowering the
    activation-heavy 3x3 work at 32x32 resolution.
    """

    def __init__(self, mid=256, branch=128):
        super().__init__()
        self.v1 = nn.Sequential(
            nn.Conv2d(256, mid, 3, padding=1, dilation=1),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
        )
        self.v2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(512, mid, 3, padding=1, dilation=1),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
        )
        self.v3 = nn.Sequential(
            nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True),
            nn.Conv2d(1024, mid, 3, padding=1, dilation=1),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
        )
        self.stage1 = nn.Sequential(
            nn.Conv2d(mid, branch, 3, padding=1, dilation=1),
            nn.BatchNorm2d(branch),
            nn.ReLU(inplace=True),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(mid, branch, 3, padding=2, dilation=2),
            nn.BatchNorm2d(branch),
            nn.ReLU(inplace=True),
        )
        self.stage3 = nn.Sequential(
            nn.Conv2d(mid, branch, 3, padding=3, dilation=3),
            nn.BatchNorm2d(branch),
            nn.ReLU(inplace=True),
        )
        self.stage4 = nn.Sequential(
            nn.Conv2d(mid, 3 * branch, 1),
            nn.BatchNorm2d(3 * branch),
            nn.ReLU(inplace=True),
        )
        self.res = nn.Sequential(
            nn.Conv2d(3 * branch, 64, 3, padding=1, dilation=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1),
            nn.ReLU(),
        )
        self.init_param()

    def forward(self, x1, x2, x3):
        x = self.v1(x1) + self.v2(x2) + self.v3(x3)
        y = torch.cat((self.stage1(x), self.stage2(x), self.stage3(x)), dim=1)
        y = y + self.stage4(x)
        return self.res(y)

    def init_param(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)


def _replace_stage2_global_attention(model, token, anchors,
                                     anchor_mlp_ratio=4.0):
    if token not in ('hybrid', 'pconv', 'mlp'):
        return model

    keep_global = anchors if token in ('hybrid', 'mlp') else set()
    old_blocks = model.blocks[2]
    global_blocks = [
        idx for idx, block in enumerate(old_blocks)
        if isinstance(getattr(block, 'attn', None), ALTGVT.Attention)
    ]
    new_blocks = []
    replaced = 0

    for idx, block in enumerate(old_blocks):
        if idx not in global_blocks or idx in keep_global:
            new_blocks.append(block)
            continue

        dim = block.norm1.normalized_shape[0]
        drop_prob = float(getattr(block.drop_path, 'drop_prob', 0.0))
        if token == 'mlp':
            new_block = MLPOnlyBlock(
                dim=dim,
                mlp_ratio=anchor_mlp_ratio,
                drop_path=drop_prob,
                norm_layer=partial(nn.LayerNorm, eps=1e-6),
            )
        else:
            new_block = PConvBlock(
                dim=dim,
                drop_path=drop_prob,
                norm_layer=partial(nn.LayerNorm, eps=1e-6),
            )
        if hasattr(new_block, 'norm1'):
            new_block.norm1.load_state_dict(block.norm1.state_dict())
        new_block.norm2.load_state_dict(block.norm2.state_dict())
        if _can_copy_mlp(new_block.mlp, block.mlp.state_dict()):
            new_block.mlp.load_state_dict(block.mlp.state_dict())
        new_blocks.append(new_block)
        replaced += 1

    model.blocks[2] = nn.ModuleList(new_blocks)
    model.token_type = token
    model.global_attention_anchors = tuple(sorted(keep_global))
    model.anchor_mlp_ratio = anchor_mlp_ratio
    print('[token] %s: replaced %d/%d stage-2 GSA blocks; anchors=%s; '
          'anchor_mlp_ratio=%s' %
          (token, replaced, len(global_blocks), sorted(keep_global),
           anchor_mlp_ratio))
    return model


def build_efficient_model(pretrained=False, token='hybrid', head='light',
                          anchors=None, anchor_mlp_ratio=4.0,
                          head_mid=256, head_branch=128):
    """Build a SapFruitNetEfficient variant.

    All variants use the convolutional token stem (CTS). ``mlp`` keeps a
    regression head for stable convergence while the other variants use the
    depthwise density head (DDH).
    """
    keep_global = (DEFAULT_GLOBAL_ATTENTION_ANCHORS if anchors is None
                   else frozenset(anchors))
    model = _LARGE_EFF_FACTORY(
        pretrained=pretrained,
        stem='conv',
        head=head,
    )
    if head == 'full' and (head_mid != 256 or head_branch != 128):
        model.regression = CompactRegression(mid=head_mid, branch=head_branch)
        model.head_width = (head_mid, head_branch)
    model = _replace_stage2_global_attention(
        model, token, keep_global, anchor_mlp_ratio=anchor_mlp_ratio)
    model.stem_type = 'conv'
    model.head_type = head
    return model
