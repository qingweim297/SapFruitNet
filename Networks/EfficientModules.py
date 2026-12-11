# -*- coding: utf-8 -*-
"""Efficient token-mixing blocks used by the SapFruitNetEfficient ablations."""
import torch
import torch.nn as nn

from timm.models.layers import DropPath


class PartialConvTokenMixer(nn.Module):
    """Spatial token mixer with no channel-mixing matrix."""

    def __init__(self, dim, n_div=4):
        super().__init__()
        self.dim_conv = max(1, dim // n_div)
        self.dim_untouched = dim - self.dim_conv
        self.dw = nn.Conv2d(
            self.dim_conv,
            self.dim_conv,
            3,
            padding=1,
            groups=self.dim_conv,
            bias=False,
        )

    def forward(self, x, H, W):
        B, N, C = x.shape
        spatial = x.transpose(1, 2).reshape(B, C, H, W)
        local = self.dw(spatial[:, :self.dim_conv])
        if self.dim_untouched:
            local = torch.cat((local, spatial[:, self.dim_conv:]), dim=1)
        return local.flatten(2).transpose(1, 2)


class PConvBlock(nn.Module):
    """Transformer block with global attention replaced by PConv."""

    def __init__(self, dim, num_heads=8, mlp_ratio=4.0, qkv_bias=False,
                 qk_scale=None, drop=0.0, attn_drop=0.0, drop_path=0.0,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm, sr_ratio=1,
                 ws=1):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.mixer = PartialConvTokenMixer(dim)
        self.gamma = nn.Parameter(torch.zeros(1, 1, dim))
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        from Networks.ALTGVT import Mlp
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=act_layer,
            drop=drop,
        )

    def forward(self, x, H, W):
        mixed = self.mixer(self.norm1(x), H, W)
        x = x + self.drop_path(self.gamma * mixed)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class MLPOnlyBlock(nn.Module):
    """Residual MLP block used when a high-resolution token mixer is pruned."""

    def __init__(self, dim, num_heads=8, mlp_ratio=4.0, qkv_bias=False,
                 qk_scale=None, drop=0.0, attn_drop=0.0, drop_path=0.0,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm, sr_ratio=1,
                 ws=1):
        super().__init__()
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        from Networks.ALTGVT import Mlp
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=act_layer,
            drop=drop,
        )

    def forward(self, x, H, W):
        return x + self.drop_path(self.mlp(self.norm2(x)))
