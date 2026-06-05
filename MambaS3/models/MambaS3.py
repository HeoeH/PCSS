"""MambaS3 implementation.
"""

import warnings
from dataclasses import dataclass
from typing import List, Optional

import abc
import torch
import torch.nn as nn
import torch.nn.functional as F

import speechbrain as sb
from speechbrain.nnet.activations import Swish
from speechbrain.nnet.attention import (
    MultiheadAttention,
    PositionalwiseFeedForward,
    RelPosMHAXL,
)
from speechbrain.nnet.hypermixing import HyperMixing
from speechbrain.nnet.normalization import LayerNorm
from speechbrain.utils.dynamic_chunk_training import DynChunkTrainConfig

# Mamba
from mamba_ssm import Mamba
from .mamba.bimamba import Mamba as BiMamba 
from .mamba.mm_bimamba import Mamba_3modal as MMBiMamba_3modal
from .mamba.mm_bimamba import Mamba_3modal_pcss_ini as MMBiMamba_3modal_pcss_ini
from .mamba.mm_bimamba import Mamba as MMBiMamba 
from .base import BaseNet



class MMMambaEncoderLayer(nn.Module):
    def __init__(
        self,
        d_model,
        d_ffn,
        activation='Swish',
        dropout=0.0,
        causal=False,
        mamba_config=None
    ):
        super().__init__()
        assert mamba_config != None

        if activation == 'Swish':
            activation = Swish
        elif activation == "GELU":
            activation = torch.nn.GELU
        else:
            activation = Swish

        bidirectional = mamba_config.pop('bidirectional')
        if causal or (not bidirectional):
            self.mamba = Mamba(
                d_model=d_model,
                **mamba_config
            )
        else:
            self.mamba = MMBiMamba(
                d_model=d_model,
                bimamba_type='v2',
                **mamba_config
            )
        mamba_config['bidirectional'] = bidirectional

        self.norm1 = LayerNorm(d_model, eps=1e-6)
        self.norm2 = LayerNorm(d_model, eps=1e-6)
        self.drop = nn.Dropout(dropout)

        self.a_downsample = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=16, stride=2, padding=8),
            nn.BatchNorm1d(d_model),
        )

    def forward(
        self,
        a_x, v_x, 
        a_inference_params = None,
        v_inference_params = None
    ):
        
        a_out1, v_out1 = self.mamba(a_x, v_x,a_inference_params,v_inference_params)
        a_out = a_x + self.norm1(a_out1)
        v_out = v_x + self.norm2(v_out1)

        return a_out, v_out

class MMMambaEncoderLayer_3modal(nn.Module):
    def __init__(
        self,
        d_model,
        d_ffn,
        activation='Swish',
        dropout=0.0,
        causal=False,
        mamba_config=None
    ):
        super().__init__()
        assert mamba_config != None

        if activation == 'Swish':
            activation = Swish
        elif activation == "GELU":
            activation = torch.nn.GELU
        else:
            activation = Swish

        bidirectional = mamba_config.pop('bidirectional')
        if causal or (not bidirectional):
            self.mamba = Mamba(
                d_model=d_model,
                **mamba_config
            )
        else:
            self.mamba = MMBiMamba_3modal(
                d_model=d_model,
                bimamba_type='v2',
                **mamba_config
            )
        mamba_config['bidirectional'] = bidirectional

        self.norm1 = LayerNorm(d_model, eps=1e-6)
        self.norm2 = LayerNorm(d_model, eps=1e-6)
        self.norm3 = LayerNorm(d_model, eps=1e-6)

        self.drop = nn.Dropout(dropout)

        self.a_downsample = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=16, stride=2, padding=8),
            nn.BatchNorm1d(d_model),
        )

    def forward(
        self,
        a_x, v_fast, v_slow,
        a_inference_params = None,
        v_inference_params_fast = None,
        v_inference_params_slow = None,
        v_fast_phy = None,
        D_fast_phy = None,
        v_slow_phy = None,
        D_slow_phy = None,
    ):

        a_out1, v_out_fast ,v_out_slow = self.mamba(a_x, v_fast, v_slow, a_inference_params, v_inference_params_fast, v_inference_params_slow)
        a_out = a_x + self.norm1(a_out1)
        v_out_fast = v_fast + self.norm2(v_out_fast)
        v_out_slow = v_slow + self.norm3(v_out_slow)

        return a_out, v_out_fast, v_out_slow


class MMMambaEncoderLayer_3modal_pcss_ini(nn.Module):
    def __init__(
        self,
        d_model,
        d_ffn,
        activation='Swish',
        dropout=0.0,
        causal=False,
        mamba_config=None
    ):
        super().__init__()
        assert mamba_config != None

        if activation == 'Swish':
            activation = Swish
        elif activation == "GELU":
            activation = torch.nn.GELU
        else:
            activation = Swish

        bidirectional = mamba_config.pop('bidirectional')
        if causal or (not bidirectional):
            self.mamba = Mamba(
                d_model=d_model,
                **mamba_config
            )
        else:
            self.mamba = MMBiMamba_3modal_pcss_ini(
                d_model=d_model,
                bimamba_type='v2',
                **mamba_config
            )
        mamba_config['bidirectional'] = bidirectional

        self.norm1 = LayerNorm(d_model, eps=1e-6)
        self.norm2 = LayerNorm(d_model, eps=1e-6)
        self.norm3 = LayerNorm(d_model, eps=1e-6)

        self.drop = nn.Dropout(dropout)

        self.a_downsample = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=16, stride=2, padding=8),
            nn.BatchNorm1d(d_model),
        )

    def forward(
        self,
        a_x, v_fast, v_slow,
        a_inference_params = None,
        v_inference_params_fast = None,
        v_inference_params_slow = None,
        v_fast_phy = None,
        D_fast_phy = None,
        v_slow_phy = None,
        D_slow_phy = None,
    ):

        a_out1, v_out_fast ,v_out_slow = self.mamba(
            a_x,
            v_fast,
            v_slow,
            a_inference_params,
            v_inference_params_fast,
            v_inference_params_slow,
            v_fast_phy=v_fast_phy,
            D_fast_phy=D_fast_phy,
            v_slow_phy=v_slow_phy,
            D_slow_phy=D_slow_phy,
        )
        a_out = a_x + self.norm1(a_out1)
        v_out_fast = v_fast + self.norm2(v_out_fast)
        v_out_slow = v_slow + self.norm3(v_out_slow)

        return a_out, v_out_fast, v_out_slow

class MMCNNEncoderLayer(nn.Module):
    def __init__(
        self,
        input_size,
        output_size,
        dropout=0.0,
        causal=False,
        dilation=1,
    ):
        super().__init__()

        self.a_conv = nn.Conv1d(input_size, output_size, 3, padding=1, dilation=dilation, bias=False)
        self.a_bn = nn.BatchNorm1d(output_size)

        self.v_conv = nn.Conv1d(input_size, output_size, 3, padding=1, dilation=dilation, bias=False)
        self.v_bn = nn.BatchNorm1d(output_size)

        self.relu = nn.ReLU()

        self.a_drop = nn.Dropout(dropout)
        self.v_drop = nn.Dropout(dropout)

        self.a_net = nn.Sequential(self.a_conv, self.a_bn, self.relu, self.a_drop)
        self.v_net = nn.Sequential(self.v_conv, self.v_bn, self.relu, self.v_drop)

        if input_size != output_size:
            self.a_skipconv = nn.Conv1d(input_size, output_size, 1, padding=0, dilation=dilation, bias=False)
            self.v_skipconv = nn.Conv1d(input_size, output_size, 1, padding=0, dilation=dilation, bias=False)
        else:
            self.a_skipconv = None
            self.v_skipconv = None

        self.init_weights()

    def init_weights(self):
        nn.init.xavier_uniform_(self.a_conv.weight.data)
        nn.init.xavier_uniform_(self.v_conv.weight.data)
        # nn.init.xavier_uniform_(self.conv2.weight.data)

    def forward(self, xa, xv):
        a_out = self.a_net(xa)
        v_out = self.v_net(xv)
        if self.a_skipconv is not None:
            xa = self.a_skipconv(xa)
        if self.v_skipconv is not None:
            xv = self.v_skipconv(xv)
        a_out = a_out+xa
        v_out = v_out+xv
        return a_out, v_out

class MambaEncoderLayer(nn.Module):
    def __init__(
        self,
        d_model,
        d_ffn,
        activation='Swish',
        dropout=0.0,
        causal=False,
        mamba_config=None
    ):
        super().__init__()
        assert mamba_config != None

        if activation == 'Swish':
            activation = Swish
        elif activation == "GELU":
            activation = torch.nn.GELU
        else:
            activation = Swish

        bidirectional = mamba_config.pop('bidirectional')
        if causal or (not bidirectional):
            self.mamba = Mamba(
                d_model=d_model,
                **mamba_config
            )
        else:
            self.mamba = BiMamba(
                d_model=d_model,
                bimamba_type='v2',
                **mamba_config
            )
        mamba_config['bidirectional'] = bidirectional

        self.norm1 = LayerNorm(d_model, eps=1e-6)
        self.drop = nn.Dropout(dropout)


    def forward(
        self,
        x, inference_params = None
    ):
        out = x + self.norm1(self.mamba(x, inference_params))
        return out

class CNNEncoderLayer(nn.Module):
    def __init__(
        self,
        input_size,
        output_size,
        dropout=0.0,
        causal=False,
        dilation=1,
    ):
        super().__init__()

        self.conv1 = nn.Conv1d(input_size, output_size, 3, padding=1, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(output_size)
        self.relu1 = nn.ReLU()
        # self.conv2 = nn.Conv1d(output_size, output_size, 5, padding=2, dilation=dilation, bias=False)
        # self.bn2 = nn.BatchNorm1d(output_size)
        # self.relu2 = nn.ReLU()

        self.drop = nn.Dropout(dropout)

        self.net = nn.Sequential(self.conv1, self.bn1, self.relu1, self.drop)

        if input_size != output_size:
            self.conv = nn.Conv1d(input_size, output_size, 1, padding=0, dilation=dilation, bias=False)
        else:
            self.conv = None
        self.init_weights()

    def init_weights(self):
        nn.init.xavier_uniform_(self.conv1.weight.data)
        # nn.init.xavier_uniform_(self.conv2.weight.data)

    def forward(self, x):
        out = self.net(x)
        if self.conv is not None:
            x = self.conv(x)
        out = out+x
        return out
    

class CoSSM_simple_nocnn(nn.Module):
    """This class implements the CoSSM encoder.
    """
    def __init__(
        self,
        num_layers,
        input_size,
        output_sizes=[256,512,512],
        d_ffn=1024,
        activation='Swish',
        dropout=0.0,
        kernel_size = 3,
        causal=False,
        mamba_config=None
    ):
        super().__init__()
        print(f'dropout={str(dropout)} is not used in Mamba.')
        prev_input_size = input_size

        # 极简：只保留一组 Mamba，通道数减小
        self.mamba_layer = MMMambaEncoderLayer(
            d_model=output_sizes[0] if len(output_sizes) > 0 else 128,
            d_ffn=d_ffn,
            dropout=dropout,
            activation=activation,
            causal=causal,
            mamba_config=mamba_config,
        )


    def forward(self, a_x, v_x, a_inference_params=None, v_inference_params=None):
        a_out = a_x
        v_out = v_x

        # 只保留短的序列长度
        min_len = min(a_out.shape[1], v_out.shape[1])
        a_out = a_out[:, :min_len, :]
        v_out = v_out[:, :min_len, :]

        # 只用一组 Mamba
        a_out, v_out = self.mamba_layer(
            a_out, v_out,
            a_inference_params=a_inference_params,
            v_inference_params=v_inference_params
        )
        return a_out, v_out
class CoSSM_3modal_feed(nn.Module):
    """This class implements the CoSSM encoder.
    """
    def __init__(
        self,
        num_layers,
        input_size,
        output_sizes=[256,512,512],
        d_ffn=1024,
        activation='Swish',
        dropout=0.0,
        kernel_size = 3,
        causal=False,
        mamba_config=None,
        inject_layers=None,
        use_multiscale_injection=True,
    ):
        super().__init__()
        print(f'dropout={str(dropout)} is not used in Mamba.')
        self.num_layers = max(1, int(num_layers))
        self.d_model = output_sizes[0] if len(output_sizes) > 0 else 128

        self.mamba_layers = nn.ModuleList([
            MMMambaEncoderLayer_3modal_pcss_ini(
                d_model=self.d_model,
                d_ffn=d_ffn,
                dropout=dropout,
                activation=activation,
                causal=causal,
                mamba_config=mamba_config,
            )
            for _ in range(self.num_layers)
        ])

        if inject_layers is None:
            mid_layer = max(0, self.num_layers // 2 - 1)
            inject_layers = [mid_layer]
        self.inject_layers = sorted(set([int(i) for i in inject_layers if 0 <= int(i) < self.num_layers]))
        if not self.inject_layers:
            self.inject_layers = [0]

        self.use_multiscale_injection = use_multiscale_injection
        if self.use_multiscale_injection:
            self.inject_layers = list(range(self.num_layers))

        self.layer_to_alpha_idx = {layer_idx: idx for idx, layer_idx in enumerate(self.inject_layers)}
        self.inject_alpha = nn.Parameter(torch.zeros(len(self.inject_layers), dtype=torch.float32))

        self.residual_proj_fast = nn.Conv2d(1, self.d_model, kernel_size=1, bias=True)
        self.residual_proj_slow = nn.Conv2d(1, self.d_model, kernel_size=1, bias=True)
        self.residual_fuse_audio = nn.Linear(self.d_model * 2, self.d_model)

    def _align_spatial_tokens(self, h_tokens, T, H, W):
        target_spatial = T * H * W
        spatial = h_tokens[:, 1:, :]
        if spatial.shape[1] != target_spatial:
            spatial = F.interpolate(
                spatial.permute(0, 2, 1),
                size=target_spatial,
                mode='linear',
                align_corners=False,
            ).permute(0, 2, 1)
        return spatial

    def _compute_residual_map(self, h_tokens, v_phy, D_phy):
        if v_phy is None or D_phy is None:
            return None

        B, T, _, H, W = v_phy.shape
        C = h_tokens.shape[-1]
        spatial = self._align_spatial_tokens(h_tokens, T, H, W)
        h_spatial = spatial.view(B, T, H, W, C).permute(0, 1, 4, 2, 3)

        h_t = h_spatial[:, :-1]
        h_t_plus_1 = h_spatial[:, 1:]
        dh_dt = h_t_plus_1 - h_t

        v_phy = v_phy[:, :-1]
        D_phy = D_phy[:, :-1]

        sobel_x = torch.tensor(
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
            device=h_tokens.device,
            dtype=h_tokens.dtype,
        ).view(1, 1, 3, 3).repeat(C, 1, 1, 1)
        sobel_y = torch.tensor(
            [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
            device=h_tokens.device,
            dtype=h_tokens.dtype,
        ).view(1, 1, 3, 3).repeat(C, 1, 1, 1)
        laplace_k = torch.tensor(
            [[0, 1, 0], [1, -4, 1], [0, 1, 0]],
            device=h_tokens.device,
            dtype=h_tokens.dtype,
        ).view(1, 1, 3, 3).repeat(C, 1, 1, 1)

        h_reshaped = h_t.reshape(B * (T - 1), C, H, W)
        grad_x = F.conv2d(h_reshaped, sobel_x, padding=1, groups=C).view(B, T - 1, C, H, W)
        grad_y = F.conv2d(h_reshaped, sobel_y, padding=1, groups=C).view(B, T - 1, C, H, W)
        laplacian = F.conv2d(h_reshaped, laplace_k, padding=1, groups=C).view(B, T - 1, C, H, W)

        vx = v_phy[:, :, 0:1, :, :]
        vy = v_phy[:, :, 1:2, :, :]
        residual = dh_dt + vx * grad_x + vy * grad_y - D_phy * laplacian
        return residual.abs().mean(dim=2, keepdim=True)

    def _residual_tokens(self, h_tokens, v_phy, D_phy, proj):
        residual_map = self._compute_residual_map(h_tokens, v_phy, D_phy)
        if residual_map is None:
            return torch.zeros_like(h_tokens)

        B, Tm1, _, H, W = residual_map.shape
        mapped = proj(residual_map.reshape(B * Tm1, 1, H, W))
        mapped = mapped.view(B, Tm1, self.d_model, H, W)
        mapped = mapped.permute(0, 1, 3, 4, 2).reshape(B, Tm1 * H * W, self.d_model)

        # Keep [CLS] token unchanged; residual is injected into spatial tokens only.
        zeros_cls = torch.zeros(B, 1, self.d_model, device=h_tokens.device, dtype=h_tokens.dtype)
        inj = torch.cat([zeros_cls, mapped], dim=1)
        if inj.shape[1] != h_tokens.shape[1]:
            inj = F.interpolate(
                inj.permute(0, 2, 1),
                size=h_tokens.shape[1],
                mode='linear',
                align_corners=False,
            ).permute(0, 2, 1)
        return inj

    def forward(
        self,
        a_x,
        v_fast,
        v_slow,
        a_inference_params=None,
        v_inference_params_fast=None,
        v_inference_params_slow=None,
        v_fast_phy=None,
        D_fast_phy=None,
        v_slow_phy=None,
        D_slow_phy=None,
    ):
        a_out = a_x
        v_out_fast = v_fast
        v_out_slow = v_slow

        # 只保留短的序列长度
        min_len = min(a_out.shape[1], v_out_fast.shape[1], v_out_slow.shape[1])
        a_out = a_out[:, :min_len, :]
        v_out_fast = v_out_fast[:, :min_len, :]
        v_out_slow = v_out_slow[:, :min_len, :]

        self.last_layer_residual_stats = []
        for li, mamba_layer in enumerate(self.mamba_layers):
            a_out, v_out_fast, v_out_slow = mamba_layer(
                a_out,
                v_out_fast,
                v_out_slow,
                a_inference_params=a_inference_params,
                v_inference_params_fast=v_inference_params_fast,
                v_inference_params_slow=v_inference_params_slow,
                v_fast_phy=v_fast_phy,
                D_fast_phy=D_fast_phy,
                v_slow_phy=v_slow_phy,
                D_slow_phy=D_slow_phy,
            )

            if li in self.layer_to_alpha_idx and li < (self.num_layers - 1):
                alpha = torch.sigmoid(self.inject_alpha[self.layer_to_alpha_idx[li]])
                inj_fast = self._residual_tokens(v_out_fast, v_fast_phy, D_fast_phy, self.residual_proj_fast)
                inj_slow = self._residual_tokens(v_out_slow, v_slow_phy, D_slow_phy, self.residual_proj_slow)

                v_out_fast = v_out_fast + alpha * inj_fast
                v_out_slow = v_out_slow + alpha * inj_slow

                audio_inj = self.residual_fuse_audio(torch.cat([inj_fast, inj_slow], dim=-1))
                a_out = a_out + alpha * audio_inj

                self.last_layer_residual_stats.append(float(alpha.detach().cpu().item()))

        return a_out, v_out_fast, v_out_slow
    
class CoSSM_3modal_feed_noini(nn.Module):
    """This class implements the CoSSM encoder.
    """
    def __init__(
        self,
        num_layers,
        input_size,
        output_sizes=[256,512,512],
        d_ffn=1024,
        activation='Swish',
        dropout=0.0,
        kernel_size = 3,
        causal=False,
        mamba_config=None,
        inject_layers=None,
        use_multiscale_injection=True,
    ):
        super().__init__()
        print(f'dropout={str(dropout)} is not used in Mamba.')
        self.num_layers = max(1, int(num_layers))
        self.d_model = output_sizes[0] if len(output_sizes) > 0 else 128

        self.mamba_layers = nn.ModuleList([
            MMMambaEncoderLayer_3modal(
                d_model=self.d_model,
                d_ffn=d_ffn,
                dropout=dropout,
                activation=activation,
                causal=causal,
                mamba_config=mamba_config,
            )
            for _ in range(self.num_layers)
        ])

        if inject_layers is None:
            mid_layer = max(0, self.num_layers // 2 - 1)
            inject_layers = [mid_layer]
        self.inject_layers = sorted(set([int(i) for i in inject_layers if 0 <= int(i) < self.num_layers]))
        if not self.inject_layers:
            self.inject_layers = [0]

        self.use_multiscale_injection = use_multiscale_injection
        if self.use_multiscale_injection:
            self.inject_layers = list(range(self.num_layers))

        self.layer_to_alpha_idx = {layer_idx: idx for idx, layer_idx in enumerate(self.inject_layers)}
        self.inject_alpha = nn.Parameter(torch.zeros(len(self.inject_layers), dtype=torch.float32))

        self.residual_proj_fast = nn.Conv2d(1, self.d_model, kernel_size=1, bias=True)
        self.residual_proj_slow = nn.Conv2d(1, self.d_model, kernel_size=1, bias=True)
        self.residual_fuse_audio = nn.Linear(self.d_model * 2, self.d_model)

    def _align_spatial_tokens(self, h_tokens, T, H, W):
        target_spatial = T * H * W
        spatial = h_tokens[:, 1:, :]
        if spatial.shape[1] != target_spatial:
            spatial = F.interpolate(
                spatial.permute(0, 2, 1),
                size=target_spatial,
                mode='linear',
                align_corners=False,
            ).permute(0, 2, 1)
        return spatial

    def _compute_residual_map(self, h_tokens, v_phy, D_phy):
        if v_phy is None or D_phy is None:
            return None

        B, T, _, H, W = v_phy.shape
        C = h_tokens.shape[-1]
        spatial = self._align_spatial_tokens(h_tokens, T, H, W)
        h_spatial = spatial.view(B, T, H, W, C).permute(0, 1, 4, 2, 3)

        h_t = h_spatial[:, :-1]
        h_t_plus_1 = h_spatial[:, 1:]
        dh_dt = h_t_plus_1 - h_t

        v_phy = v_phy[:, :-1]
        D_phy = D_phy[:, :-1]

        sobel_x = torch.tensor(
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
            device=h_tokens.device,
            dtype=h_tokens.dtype,
        ).view(1, 1, 3, 3).repeat(C, 1, 1, 1)
        sobel_y = torch.tensor(
            [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
            device=h_tokens.device,
            dtype=h_tokens.dtype,
        ).view(1, 1, 3, 3).repeat(C, 1, 1, 1)
        laplace_k = torch.tensor(
            [[0, 1, 0], [1, -4, 1], [0, 1, 0]],
            device=h_tokens.device,
            dtype=h_tokens.dtype,
        ).view(1, 1, 3, 3).repeat(C, 1, 1, 1)

        h_reshaped = h_t.reshape(B * (T - 1), C, H, W)
        grad_x = F.conv2d(h_reshaped, sobel_x, padding=1, groups=C).view(B, T - 1, C, H, W)
        grad_y = F.conv2d(h_reshaped, sobel_y, padding=1, groups=C).view(B, T - 1, C, H, W)
        laplacian = F.conv2d(h_reshaped, laplace_k, padding=1, groups=C).view(B, T - 1, C, H, W)

        vx = v_phy[:, :, 0:1, :, :]
        vy = v_phy[:, :, 1:2, :, :]
        residual = dh_dt + vx * grad_x + vy * grad_y - D_phy * laplacian
        return residual.abs().mean(dim=2, keepdim=True)

    def _residual_tokens(self, h_tokens, v_phy, D_phy, proj):
        residual_map = self._compute_residual_map(h_tokens, v_phy, D_phy)
        if residual_map is None:
            return torch.zeros_like(h_tokens)

        B, Tm1, _, H, W = residual_map.shape
        mapped = proj(residual_map.reshape(B * Tm1, 1, H, W))
        mapped = mapped.view(B, Tm1, self.d_model, H, W)
        mapped = mapped.permute(0, 1, 3, 4, 2).reshape(B, Tm1 * H * W, self.d_model)

        # Keep [CLS] token unchanged; residual is injected into spatial tokens only.
        zeros_cls = torch.zeros(B, 1, self.d_model, device=h_tokens.device, dtype=h_tokens.dtype)
        inj = torch.cat([zeros_cls, mapped], dim=1)
        if inj.shape[1] != h_tokens.shape[1]:
            inj = F.interpolate(
                inj.permute(0, 2, 1),
                size=h_tokens.shape[1],
                mode='linear',
                align_corners=False,
            ).permute(0, 2, 1)
        return inj

    def forward(
        self,
        a_x,
        v_fast,
        v_slow,
        a_inference_params=None,
        v_inference_params_fast=None,
        v_inference_params_slow=None,
        v_fast_phy=None,
        D_fast_phy=None,
        v_slow_phy=None,
        D_slow_phy=None,
    ):
        a_out = a_x
        v_out_fast = v_fast
        v_out_slow = v_slow

        # 只保留短的序列长度
        min_len = min(a_out.shape[1], v_out_fast.shape[1], v_out_slow.shape[1])
        a_out = a_out[:, :min_len, :]
        v_out_fast = v_out_fast[:, :min_len, :]
        v_out_slow = v_out_slow[:, :min_len, :]

        self.last_layer_residual_stats = []
        for li, mamba_layer in enumerate(self.mamba_layers):
            a_out, v_out_fast, v_out_slow = mamba_layer(
                a_out,
                v_out_fast,
                v_out_slow,
                a_inference_params=a_inference_params,
                v_inference_params_fast=v_inference_params_fast,
                v_inference_params_slow=v_inference_params_slow,
                v_fast_phy=v_fast_phy,
                D_fast_phy=D_fast_phy,
                v_slow_phy=v_slow_phy,
                D_slow_phy=D_slow_phy,
            )

            if li in self.layer_to_alpha_idx and li < (self.num_layers - 1):
                alpha = torch.sigmoid(self.inject_alpha[self.layer_to_alpha_idx[li]])
                inj_fast = self._residual_tokens(v_out_fast, v_fast_phy, D_fast_phy, self.residual_proj_fast)
                inj_slow = self._residual_tokens(v_out_slow, v_slow_phy, D_slow_phy, self.residual_proj_slow)

                v_out_fast = v_out_fast + alpha * inj_fast
                v_out_slow = v_out_slow + alpha * inj_slow

                audio_inj = self.residual_fuse_audio(torch.cat([inj_fast, inj_slow], dim=-1))
                a_out = a_out + alpha * audio_inj

                self.last_layer_residual_stats.append(float(alpha.detach().cpu().item()))

        return a_out, v_out_fast, v_out_slow
class CoSSM_3modal(nn.Module):
    """This class implements the CoSSM encoder.
    """
    def __init__(
        self,
        num_layers,
        input_size,
        output_sizes=[256,512,512],
        d_ffn=1024,
        activation='Swish',
        dropout=0.0,
        kernel_size = 3,
        causal=False,
        mamba_config=None
    ):
        super().__init__()
        print(f'dropout={str(dropout)} is not used in Mamba.')
        prev_input_size = input_size

        # 极简：只保留一组 Mamba，通道数减小
        self.mamba_layer = MMMambaEncoderLayer_3modal(
            d_model=output_sizes[0] if len(output_sizes) > 0 else 128,
            d_ffn=d_ffn,
            dropout=dropout,
            activation=activation,
            causal=causal,
            mamba_config=mamba_config,
        )


    def forward(self, a_x, v_fast, v_slow, a_inference_params=None, v_inference_params_fast=None, v_inference_params_slow=None):
        a_out = a_x
        v_out_fast = v_fast
        v_out_slow = v_slow

        # 只保留短的序列长度
        min_len = min(a_out.shape[1], v_out_fast.shape[1], v_out_slow.shape[1])
        a_out = a_out[:, :min_len, :]
        v_out_fast = v_out_fast[:, :min_len, :]
        v_out_slow = v_out_slow[:, :min_len, :]

        # 只用一组 Mamba
        a_out, v_out_fast, v_out_slow = self.mamba_layer(
            a_out, v_out_fast, v_out_slow,
            a_inference_params=a_inference_params,
            v_inference_params_fast=v_inference_params_fast,
            v_inference_params_slow=v_inference_params_slow
        )
        return a_out, v_out_fast, v_out_slow

class CoSSM_3modal_pcss_ini(nn.Module):
    """This class implements the CoSSM encoder.
    """
    def __init__(
        self,
        num_layers,
        input_size,
        output_sizes=[256,512,512],
        d_ffn=1024,
        activation='Swish',
        dropout=0.0,
        kernel_size = 3,
        causal=False,
        mamba_config=None
    ):
        super().__init__()
        print(f'dropout={str(dropout)} is not used in Mamba.')
        prev_input_size = input_size

        # 极简：只保留一组 Mamba，通道数减小
        self.mamba_layer = MMMambaEncoderLayer_3modal_pcss_ini(
            d_model=output_sizes[0] if len(output_sizes) > 0 else 128,
            d_ffn=d_ffn,
            dropout=dropout,
            activation=activation,
            causal=causal,
            mamba_config=mamba_config,
        )


    def forward(
        self,
        a_x,
        v_fast,
        v_slow,
        a_inference_params=None,
        v_inference_params_fast=None,
        v_inference_params_slow=None,
        v_fast_phy=None,
        D_fast_phy=None,
        v_slow_phy=None,
        D_slow_phy=None,
    ):
        a_out = a_x
        v_out_fast = v_fast
        v_out_slow = v_slow

        # 只保留短的序列长度
        min_len = min(a_out.shape[1], v_out_fast.shape[1], v_out_slow.shape[1])
        a_out = a_out[:, :min_len, :]
        v_out_fast = v_out_fast[:, :min_len, :]
        v_out_slow = v_out_slow[:, :min_len, :]

        # 只用一组 Mamba
        a_out, v_out_fast, v_out_slow = self.mamba_layer(
            a_out, v_out_fast, v_out_slow,
            a_inference_params=a_inference_params,
            v_inference_params_fast=v_inference_params_fast,
            v_inference_params_slow=v_inference_params_slow,
            v_fast_phy=v_fast_phy,
            D_fast_phy=D_fast_phy,
            v_slow_phy=v_slow_phy,
            D_slow_phy=D_slow_phy,
        )
        return a_out, v_out_fast, v_out_slow

class CoSSM_simple(nn.Module):
    """This class implements the CoSSM encoder.
    """
    def __init__(
        self,
        num_layers,
        input_size,
        output_sizes=[256,512,512],
        d_ffn=1024,
        activation='Swish',
        dropout=0.0,
        kernel_size = 3,
        causal=False,
        mamba_config=None
    ):
        super().__init__()
        print(f'dropout={str(dropout)} is not used in Mamba.')
        prev_input_size = input_size

        # 极简：只保留一组 CNN+Mamba，通道数减小
        self.cnn_layer = MMCNNEncoderLayer(
            input_size=input_size,
            output_size=output_sizes[0] if len(output_sizes) > 0 else 128,
            dropout=dropout
        )
        self.mamba_layer = MMMambaEncoderLayer(
            d_model=output_sizes[0] if len(output_sizes) > 0 else 128,
            d_ffn=d_ffn,
            dropout=dropout,
            activation=activation,
            causal=causal,
            mamba_config=mamba_config,
        )


    def forward(self, a_x, v_x, a_inference_params=None, v_inference_params=None):
        a_out = a_x
        v_out = v_x

        # 只保留短的序列长度
        min_len = min(a_out.shape[1], v_out.shape[1])
        a_out = a_out[:, :min_len, :]
        v_out = v_out[:, :min_len, :]

        # 一组 CNN+Mamba
        a_out_cnn = a_out.permute(0, 2, 1)
        v_out_cnn = v_out.permute(0, 2, 1)
        a_out_cnn, v_out_cnn = self.cnn_layer(a_out_cnn, v_out_cnn)
        a_out = a_out_cnn.permute(0, 2, 1)
        v_out = v_out_cnn.permute(0, 2, 1)
        a_out, v_out = self.mamba_layer(
            a_out, v_out,
            a_inference_params=a_inference_params,
            v_inference_params=v_inference_params
        )
        return a_out, v_out
class CoSSM(nn.Module):
    """This class implements the CoSSM encoder.
    """
    def __init__(
        self,
        num_layers,
        input_size,
        output_sizes=[256,512,512],
        d_ffn=1024,
        activation='Swish',
        dropout=0.0,
        kernel_size = 3,
        causal=False,
        mamba_config=None
    ):
        super().__init__()
        print(f'dropout={str(dropout)} is not used in Mamba.')
        prev_input_size = input_size

        cnn_list = []
        mamba_list = []
        # print(output_sizes)
        for i in range(len(output_sizes)):
            cnn_list.append(MMCNNEncoderLayer(
                    input_size = input_size if i<1 else output_sizes[i-1],
                    output_size = output_sizes[i],
                    dropout=dropout
                ))
            mamba_list.append(MMMambaEncoderLayer(
                    d_model=output_sizes[i],
                    d_ffn=d_ffn,
                    dropout=dropout,
                    activation=activation,
                    causal=causal,
                    mamba_config=mamba_config,
                ))

        self.mamba_layers = torch.nn.ModuleList(mamba_list)
        self.cnn_layers = torch.nn.ModuleList(cnn_list)


    def forward(self, a_x, v_x, a_inference_params=None, v_inference_params=None):
        a_out = a_x
        v_out = v_x

        # 在处理前解决序列长度不匹配问题
        a_seq_len = a_out.shape[1]
        v_seq_len = v_out.shape[1]
        
        # 对齐序列长度 - 选择较长的序列长度作为目标
        target_len = max(a_seq_len, v_seq_len)
        
        if a_seq_len != target_len:
            # 使用线性插值调整灰阶特征的序列长度
            a_out_resized = torch.zeros((a_out.shape[0], target_len, a_out.shape[2]), 
                                    device=a_out.device, dtype=a_out.dtype)
            for b in range(a_out.shape[0]):  # 对每个批次样本单独处理
                for c in range(a_out.shape[2]):  # 对每个通道单独处理
                    a_out_resized[b, :, c] = F.interpolate(
                        a_out[b, :, c].unsqueeze(0).unsqueeze(0), 
                        size=target_len, 
                        mode='linear', 
                        align_corners=False
                    ).squeeze(0).squeeze(0)
            a_out = a_out_resized
        
        if v_seq_len != target_len:
            # 使用线性插值调整造影特征的序列长度
            v_out_resized = torch.zeros((v_out.shape[0], target_len, v_out.shape[2]), 
                                    device=v_out.device, dtype=v_out.dtype)
            for b in range(v_out.shape[0]):
                for c in range(v_out.shape[2]):
                    v_out_resized[b, :, c] = F.interpolate(
                        v_out[b, :, c].unsqueeze(0).unsqueeze(0), 
                        size=target_len, 
                        mode='linear', 
                        align_corners=False
                    ).squeeze(0).squeeze(0)
            v_out = v_out_resized
        
        # print(f"After resizing: a_out.shape: {a_out.shape}, v_out.shape: {v_out.shape}")

        for cnn_layer, mamba_layer in zip(self.cnn_layers, self.mamba_layers):
            # 转置为CNN期望的格式
            a_out_cnn = a_out.permute(0, 2, 1)  # [B, L, C] -> [B, C, L]
            v_out_cnn = v_out.permute(0, 2, 1)  # [B, L, C] -> [B, C, L]
            
            # 通过CNN层
            a_out_cnn, v_out_cnn = cnn_layer(a_out_cnn, v_out_cnn)
            
            # 转回Mamba期望的格式
            a_out = a_out_cnn.permute(0, 2, 1)  # [B, C, L] -> [B, L, C]
            v_out = v_out_cnn.permute(0, 2, 1)  # [B, C, L] -> [B, L, C]
            
            # 通过Mamba层
            a_out, v_out = mamba_layer(
                a_out, v_out,
                a_inference_params=a_inference_params,
                v_inference_params=v_inference_params
            )
                
        return a_out, v_out

class EnSSM(nn.Module):
    """This class implements the EnSSM encoder.
    """
    def __init__(
        self,
        num_layers,
        input_size,
        output_sizes=[256,512,512],
        d_ffn=1024,
        activation='Swish',
        dropout=0.0,
        causal=False,
        mamba_config=None
    ):
        super().__init__()
        print(f'dropout={str(dropout)} is not used in Mamba.')
        prev_input_size = input_size

        cnn_list = []
        mamba_list = []
        # print(output_sizes)
        for i in range(len(output_sizes)):
            cnn_list.append(CNNEncoderLayer(
                    input_size = input_size if i<1 else output_sizes[i-1],
                    output_size = output_sizes[i],
                    dropout=dropout
                ))
            mamba_list.append(MambaEncoderLayer(
                    d_model=output_sizes[i],
                    d_ffn=d_ffn,
                    dropout=dropout,
                    activation=activation,
                    causal=causal,
                    mamba_config=mamba_config,
                ))

        self.mamba_layers = torch.nn.ModuleList(mamba_list)
        self.cnn_layers = torch.nn.ModuleList(cnn_list)


    def forward(
        self,
        x,
        inference_params = None,
    ):
        out = x

        for cnn_layer, mamba_layer in zip(self.cnn_layers, self.mamba_layers):
            out  = cnn_layer(out.permute(0,2,1))
            out = out.permute(0,2,1)
            out = mamba_layer(
                out,
                inference_params = inference_params,
            )

        return out




class MambaS3_3modal_pinn_plus_pcss_ini_feed(BaseNet):

    def __init__(self, huijie_input_size=161, zaoying_input_size=161, mm_input_size=128, mm_output_sizes=[256,64], d_ffn=1024, num_layers=8, dropout=0.1, activation='Swish', causal=False, mamba_config=None,num_classes=2):
        super().__init__()

        self.cossm_encoder = CoSSM_3modal_feed(num_layers,
                                         mm_input_size,
                                    mm_output_sizes,
                                    d_ffn,
                                    activation=activation,
                                    dropout=dropout,
                                    causal=causal,
                                    mamba_config=mamba_config)

        self.conv_audio = nn.Conv1d(huijie_input_size, mm_input_size, 1, padding=0, dilation=1, bias=False)
        self.conv_video = nn.Conv1d(zaoying_input_size, mm_input_size, 1, padding=0, dilation=1, bias=False)
        
        self.enssm_encoder = EnSSM(num_layers,
                                    mm_output_sizes[-1]*2,
                                    [mm_output_sizes[-1]*2],
                                    d_ffn,
                                    activation=activation,
                                    dropout=dropout,
                                    causal=causal,
                                    mamba_config=mamba_config)
        
        self.pool = nn.AdaptiveMaxPool1d(1)

        self.num_classes = num_classes

        self.output = nn.Sequential(
            nn.Linear(384*3, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Linear(384, self.num_classes)
        )
        self.m = nn.Sigmoid()

        # Project gray spatial tokens to contrast channel dimension before fusion
        self.gray_to_contrast_fast = nn.Linear(mm_input_size, mm_input_size)
        self.gray_to_contrast_slow = nn.Linear(mm_input_size, mm_input_size)
        self.fusion_alpha = 0.8

        nn.init.xavier_uniform_(self.conv_audio.weight.data)
        nn.init.xavier_uniform_(self.conv_video.weight.data)
        
    def calculate_pde_loss(self, h, v, D, dt=1):
        # h: [B, 1+T*H*W, C]
        # v: [B, T, 2, H, W]
        # D: [B, T, 1, H, W]
        
        B, T, _, H, W = v.shape
        C = h.shape[-1]
        
        # Extract spatial features
        h_spatial = h[:, 1:, :] # [B, T*H*W, C]
        h_spatial = h_spatial.view(B, T, H, W, C).permute(0, 1, 4, 2, 3) # [B, T, C, H, W]
        
        # 1. Time derivative
        h_t = h_spatial[:, :-1]
        h_t_plus_1 = h_spatial[:, 1:]
        dh_dt = (h_t_plus_1 - h_t) / dt
        
        # Align v and D
        v = v[:, :-1]
        D = D[:, :-1]
        
        # 2. Spatial gradients
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=h.device, dtype=h.dtype).view(1, 1, 3, 3).repeat(C, 1, 1, 1)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], device=h.device, dtype=h.dtype).view(1, 1, 3, 3).repeat(C, 1, 1, 1)
        
        h_reshaped = h_t.reshape(B*(T-1), C, H, W)
        
        grad_x = F.conv2d(h_reshaped, sobel_x, padding=1, groups=C)
        grad_y = F.conv2d(h_reshaped, sobel_y, padding=1, groups=C)
        
        grad_x = grad_x.view(B, T-1, C, H, W)
        grad_y = grad_y.view(B, T-1, C, H, W)
        
        vx = v[:, :, 0:1, :, :]
        vy = v[:, :, 1:2, :, :]
        
        v_dot_grad = vx * grad_x + vy * grad_y
        
        # 3. Laplacian
        laplace_k = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], device=h.device, dtype=h.dtype).view(1, 1, 3, 3).repeat(C, 1, 1, 1)
        laplacian = F.conv2d(h_reshaped, laplace_k, padding=1, groups=C)
        laplacian = laplacian.view(B, T-1, C, H, W)
        
        D_term = D * laplacian
        
        residual = dh_dt + v_dot_grad - D_term
        loss = torch.mean(residual**2)
        return loss

    def calculate_reg_loss(self, v, D, eps_v=1e-2, eps_d=1e-3):
            # eps_v: Clinical perfusion speed threshold ~0.1mm/s -> ~0.01 pixels/frame
            # eps_d: Effective dispersion threshold ~0.01mm^2/s -> ~0.0015 pixels^2/frame
            v_norm = torch.norm(v, dim=2, keepdim=True)
            loss_v = torch.mean(F.relu(eps_v - v_norm))
            loss_d = torch.mean(F.relu(eps_d - D))
            return loss_v + loss_d

    def feature_extractor(self, gray_fast, gray_slow, contrast_fast, contrast_slow, v_fast, D_fast, v_slow, D_slow, padding_mask=None, a_inference_params = None, v_inference_params_fast = None, v_inference_params_slow = None, dt: float = 1):
        # Fuse gray and contrast spatial tokens (contrast-first) before PDE loss
        h_fast_ceus_spatial = contrast_fast[:, 1:, :]
        h_fast_gray_spatial = gray_fast[:, 1:, :]
        h_fast_gray_proj = self.gray_to_contrast_fast(h_fast_gray_spatial)
        h_fast_fusion_spatial = self.fusion_alpha * h_fast_ceus_spatial + (1 - self.fusion_alpha) * h_fast_gray_proj
        h_fast_fusion = torch.cat([contrast_fast[:, 0:1, :], h_fast_fusion_spatial], dim=1)

        h_slow_ceus_spatial = contrast_slow[:, 1:, :]
        h_slow_gray_spatial = gray_slow[:, 1:, :]
        h_slow_gray_proj = self.gray_to_contrast_slow(h_slow_gray_spatial)
        h_slow_fusion_spatial = self.fusion_alpha * h_slow_ceus_spatial + (1 - self.fusion_alpha) * h_slow_gray_proj
        h_slow_fusion = torch.cat([contrast_slow[:, 0:1, :], h_slow_fusion_spatial], dim=1)

        # Calculate PDE Loss (dt should match contrast frame interval)
        loss_pde_fast = self.calculate_pde_loss(h_fast_fusion, v_fast, D_fast, dt=dt)
        loss_pde_slow = self.calculate_pde_loss(h_slow_fusion, v_slow, D_slow, dt=dt)
        loss_reg_fast = self.calculate_reg_loss(v_fast, D_fast)
        loss_reg_slow = self.calculate_reg_loss(v_slow, D_slow)
        
        self.pde_loss = loss_pde_fast + loss_pde_slow + loss_reg_fast + loss_reg_slow
        
        # Fusion
        # Use gray_fast as the main gray input
        huijie, zaoying_fast, zaoying_slow = self.cossm_encoder(
            gray_fast,
            contrast_fast,
            contrast_slow,
            a_inference_params,
            v_inference_params_fast,
            v_inference_params_slow,
            v_fast_phy=v_fast,
            D_fast_phy=D_fast,
            v_slow_phy=v_slow,
            D_slow_phy=D_slow,
        )
        
        x = torch.cat([huijie,zaoying_fast,zaoying_slow],dim=-1)
        x = self.pool(x.permute(0,2,1)).squeeze(-1)
        return x

    def classifier(self, x):
        return self.output(x)
        
    def forward(self, gray_fast, gray_slow, contrast_fast, contrast_slow, v_fast, D_fast, v_slow, D_slow, dt: float = 1):
        x = self.feature_extractor(gray_fast, gray_slow, contrast_fast, contrast_slow, v_fast, D_fast, v_slow, D_slow, dt=dt)
        logits = self.classifier(x)
        return logits, self.pde_loss




    



class MambaS3(BaseNet):

    def __init__(self, huijie_input_size=161, zaoying_input_size=161, mm_input_size=128, mm_output_sizes=[256,64], d_ffn=1024, num_layers=8, dropout=0.1, activation='Swish', causal=False, mamba_config=None):
        super().__init__()

        self.cossm_encoder = CoSSM(num_layers,
                                         mm_input_size,
                                    mm_output_sizes,
                                    d_ffn,
                                    activation=activation,
                                    dropout=dropout,
                                    causal=causal,
                                    mamba_config=mamba_config)

        self.conv_audio = nn.Conv1d(huijie_input_size, mm_input_size, 1, padding=0, dilation=1, bias=False)
        self.conv_video = nn.Conv1d(zaoying_input_size, mm_input_size, 1, padding=0, dilation=1, bias=False)
        
        self.enssm_encoder = EnSSM(num_layers,
                                    mm_output_sizes[-1]*2,
                                    [mm_output_sizes[-1]*2],
                                    d_ffn,
                                    activation=activation,
                                    dropout=dropout,
                                    causal=causal,
                                    mamba_config=mamba_config)
        
        self.pool = nn.AdaptiveMaxPool1d(1)

        self.output = nn.Linear(mm_output_sizes[-1]*2, 1)
        self.m = nn.Sigmoid()

        nn.init.xavier_uniform_(self.conv_audio.weight.data)
        nn.init.xavier_uniform_(self.conv_video.weight.data)
        

    def feature_extractor(self, x, padding_mask=None, a_inference_params = None, v_inference_params = None):
        xa = x[:, :, 136:]
        xv = x[:, :, :136]
        xa = self.conv_audio(xa.permute(0,2,1)).permute(0,2,1)
        xv = self.conv_video(xv.permute(0,2,1)).permute(0,2,1)

        xa, xv = self.cossm_encoder(xa, xv, a_inference_params, v_inference_params)

        x = torch.cat([xa,xv],dim=-1)
        x = self.enssm_encoder(x)
        
        if padding_mask is not None:
            x = x * (padding_mask.unsqueeze(-1).float())
            x = x.sum(dim=1) / (padding_mask.unsqueeze(-1).float()
                                ).sum(dim=1, keepdim=False)  # Compute average
        else:
            x = self.pool(x.permute(0,2,1)).squeeze(-1)
        return x

    def classifier(self, x):
        return self.output(x)





