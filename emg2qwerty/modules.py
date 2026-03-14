# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import math
from collections.abc import Sequence

import torch
from torch import nn


class SpectrogramNorm(nn.Module):
    """A `torch.nn.Module` that applies 2D batch normalization over spectrogram
    per electrode channel per band. Inputs must be of shape
    (T, N, num_bands, electrode_channels, frequency_bins).

    With left and right bands and 16 electrode channels per band, spectrograms
    corresponding to each of the 2 * 16 = 32 channels are normalized
    independently using `nn.BatchNorm2d` such that stats are computed
    over (N, freq, time) slices.

    Args:
        channels (int): Total number of electrode channels across bands
            such that the normalization statistics are calculated per channel.
            Should be equal to num_bands * electrode_chanels.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels

        self.batch_norm = nn.BatchNorm2d(channels)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        T, N, bands, C, freq = inputs.shape  # (T, N, bands=2, C=16, freq)
        assert self.channels == bands * C

        x = inputs.movedim(0, -1)  # (N, bands=2, C=16, freq, T)
        x = x.reshape(N, bands * C, freq, T)
        x = self.batch_norm(x)
        x = x.reshape(N, bands, C, freq, T)
        return x.movedim(-1, 0)  # (T, N, bands=2, C=16, freq)


class RotationInvariantMLP(nn.Module):
    """A `torch.nn.Module` that takes an input tensor of shape
    (T, N, electrode_channels, ...) corresponding to a single band, applies
    an MLP after shifting/rotating the electrodes for each positional offset
    in ``offsets``, and pools over all the outputs.

    Returns a tensor of shape (T, N, mlp_features[-1]).

    Args:
        in_features (int): Number of input features to the MLP. For an input of
            shape (T, N, C, ...), this should be equal to C * ... (that is,
            the flattened size from the channel dim onwards).
        mlp_features (list): List of integers denoting the number of
            out_features per layer in the MLP.
        pooling (str): Whether to apply mean or max pooling over the outputs
            of the MLP corresponding to each offset. (default: "mean")
        offsets (list): List of positional offsets to shift/rotate the
            electrode channels by. (default: ``(-1, 0, 1)``).
    """

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        pooling: str = "mean",
        offsets: Sequence[int] = (-1, 0, 1),
    ) -> None:
        super().__init__()

        assert len(mlp_features) > 0
        mlp: list[nn.Module] = []
        for out_features in mlp_features:
            mlp.extend(
                [
                    nn.Linear(in_features, out_features),
                    nn.ReLU(),
                ]
            )
            in_features = out_features
        self.mlp = nn.Sequential(*mlp)

        assert pooling in {"max", "mean"}, f"Unsupported pooling: {pooling}"
        self.pooling = pooling

        self.offsets = offsets if len(offsets) > 0 else (0,)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs  # (T, N, C, ...)

        # Create a new dim for band rotation augmentation with each entry
        # corresponding to the original tensor with its electrode channels
        # shifted by one of ``offsets``:
        # (T, N, C, ...) -> (T, N, rotation, C, ...)
        x = torch.stack([x.roll(offset, dims=2) for offset in self.offsets], dim=2)

        # Flatten features and pass through MLP:
        # (T, N, rotation, C, ...) -> (T, N, rotation, mlp_features[-1])
        x = self.mlp(x.flatten(start_dim=3))

        # Pool over rotations:
        # (T, N, rotation, mlp_features[-1]) -> (T, N, mlp_features[-1])
        if self.pooling == "max":
            return x.max(dim=2).values
        else:
            return x.mean(dim=2)


class MultiBandRotationInvariantMLP(nn.Module):
    """A `torch.nn.Module` that applies a separate instance of
    `RotationInvariantMLP` per band for inputs of shape
    (T, N, num_bands, electrode_channels, ...).

    Returns a tensor of shape (T, N, num_bands, mlp_features[-1]).

    Args:
        in_features (int): Number of input features to the MLP. For an input
            of shape (T, N, num_bands, C, ...), this should be equal to
            C * ... (that is, the flattened size from the channel dim onwards).
        mlp_features (list): List of integers denoting the number of
            out_features per layer in the MLP.
        pooling (str): Whether to apply mean or max pooling over the outputs
            of the MLP corresponding to each offset. (default: "mean")
        offsets (list): List of positional offsets to shift/rotate the
            electrode channels by. (default: ``(-1, 0, 1)``).
        num_bands (int): ``num_bands`` for an input of shape
            (T, N, num_bands, C, ...). (default: 2)
        stack_dim (int): The dimension along which the left and right data
            are stacked. (default: 2)
    """

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        pooling: str = "mean",
        offsets: Sequence[int] = (-1, 0, 1),
        num_bands: int = 2,
        stack_dim: int = 2,
    ) -> None:
        super().__init__()
        self.num_bands = num_bands
        self.stack_dim = stack_dim

        # One MLP per band
        self.mlps = nn.ModuleList(
            [
                RotationInvariantMLP(
                    in_features=in_features,
                    mlp_features=mlp_features,
                    pooling=pooling,
                    offsets=offsets,
                )
                for _ in range(num_bands)
            ]
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        assert inputs.shape[self.stack_dim] == self.num_bands

        inputs_per_band = inputs.unbind(self.stack_dim)
        outputs_per_band = [
            mlp(_input) for mlp, _input in zip(self.mlps, inputs_per_band)
        ]
        return torch.stack(outputs_per_band, dim=self.stack_dim)


class TDSConv2dBlock(nn.Module):
    """A 2D temporal convolution block as per "Sequence-to-Sequence Speech
    Recognition with Time-Depth Separable Convolutions, Hannun et al"
    (https://arxiv.org/abs/1904.02619).

    Args:
        channels (int): Number of input and output channels. For an input of
            shape (T, N, num_features), the invariant we want is
            channels * width = num_features.
        width (int): Input width. For an input of shape (T, N, num_features),
            the invariant we want is channels * width = num_features.
        kernel_width (int): The kernel size of the temporal convolution.
    """

    def __init__(self, channels: int, width: int, kernel_width: int) -> None:
        super().__init__()
        self.channels = channels
        self.width = width

        self.conv2d = nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=(1, kernel_width),
        )
        self.relu = nn.ReLU()
        self.layer_norm = nn.LayerNorm(channels * width)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        T_in, N, C = inputs.shape  # TNC

        # TNC -> NCT -> NcwT
        x = inputs.movedim(0, -1).reshape(N, self.channels, self.width, T_in)
        x = self.conv2d(x)
        x = self.relu(x)
        x = x.reshape(N, C, -1).movedim(-1, 0)  # NcwT -> NCT -> TNC

        # Skip connection after downsampling
        T_out = x.shape[0]
        x = x + inputs[-T_out:]

        # Layer norm over C
        return self.layer_norm(x)  # TNC


class TDSFullyConnectedBlock(nn.Module):
    """A fully connected block as per "Sequence-to-Sequence Speech
    Recognition with Time-Depth Separable Convolutions, Hannun et al"
    (https://arxiv.org/abs/1904.02619).

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
    """

    def __init__(self, num_features: int) -> None:
        super().__init__()

        self.fc_block = nn.Sequential(
            nn.Linear(num_features, num_features),
            nn.ReLU(),
            nn.Linear(num_features, num_features),
        )
        self.layer_norm = nn.LayerNorm(num_features)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs  # TNC
        x = self.fc_block(x)
        x = x + inputs
        return self.layer_norm(x)  # TNC


class TDSConvEncoder(nn.Module):
    """A time depth-separable convolutional encoder composing a sequence
    of `TDSConv2dBlock` and `TDSFullyConnectedBlock` as per
    "Sequence-to-Sequence Speech Recognition with Time-Depth Separable
    Convolutions, Hannun et al" (https://arxiv.org/abs/1904.02619).

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
        block_channels (list): A list of integers indicating the number
            of channels per `TDSConv2dBlock`.
        kernel_width (int): The kernel size of the temporal convolutions.
    """

    def __init__(
        self,
        num_features: int,
        block_channels: Sequence[int] = (24, 24, 24, 24),
        kernel_width: int = 32,
    ) -> None:
        super().__init__()

        assert len(block_channels) > 0
        tds_conv_blocks: list[nn.Module] = []
        for channels in block_channels:
            assert (
                num_features % channels == 0
            ), "block_channels must evenly divide num_features"
            tds_conv_blocks.extend(
                [
                    TDSConv2dBlock(channels, num_features // channels, kernel_width),
                    TDSFullyConnectedBlock(num_features),
                ]
            )
        self.tds_conv_blocks = nn.Sequential(*tds_conv_blocks)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.tds_conv_blocks(inputs)  # (T, N, num_features)


# --- Transformer encoder building blocks (shared) ---


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for (T, N, d_model)."""

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 10000) -> None:
        super().__init__()
        self.d_model = d_model  # required for dynamic forward
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.size(0)
        position = torch.arange(T, device=x.device, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, self.d_model, 2, device=x.device).float()
            * (-math.log(10000.0) / self.d_model)
        )
        pe = torch.zeros(T, 1, x.size(-1), device=x.device, dtype=x.dtype)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        return self.dropout(x + pe)


class TransformerEncoderBlock(nn.Module):
    """Vanilla Transformer encoder for (T, N, d_model). Uses standard softmax attention."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=False,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = self.pos_encoder(inputs)
        return self.transformer(x)


# --- 1. Linear Attention (kernel-based, O(T)) ---


def _elu_plus_one(x: torch.Tensor) -> torch.Tensor:
    """Feature map phi(x) = elu(x) + 1 for linear attention."""
    return torch.nn.functional.elu(x) + 1.0


class LinearAttentionLayer(nn.Module):
    """Single layer using kernel-based linear attention. O(T) instead of O(T^2)."""

    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.nhead = nhead
        self.head_dim = d_model // nhead
        assert self.head_dim * nhead == d_model
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (T, N, d_model)
        T, N, D = x.shape
        h = self.nhead
        d = self.head_dim

        q = self.q_proj(x).view(T, N, h, d).transpose(0, 1)  # (N, T, h, d)
        k = self.k_proj(x).view(T, N, h, d).transpose(0, 1)  # (N, T, h, d)
        v = self.v_proj(x).view(T, N, h, d).transpose(0, 1)  # (N, T, h, d)

        q = _elu_plus_one(q)  # (N, T, h, d)
        k = _elu_plus_one(k)  # (N, T, h, d)

        # Linear attention: output = phi(Q) @ (phi(K).T @ V) / (phi(Q) @ (phi(K).T @ 1))
        kv = torch.einsum("nthd,nthe->nhde", k, v)  # (N, h, d, d)  K^T V
        k1 = k.sum(dim=1)  # (N, h, d)  K^T @ 1
        qkv = torch.einsum("nthd,nhde->nthe", q, kv)  # (N, T, h, d)
        qk1 = torch.einsum("nthd,nhd->nth", q, k1)  # (N, T, h)
        qk1 = qk1.unsqueeze(-1).clamp(min=1e-6)
        out = (qkv / qk1).transpose(0, 1).contiguous().view(T, N, D)
        out = self.out_proj(self.dropout(out))
        return self.norm(x + out)


class LinearAttentionEncoder(nn.Module):
    """Transformer-style encoder with kernel-based linear attention. O(T) complexity."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(LinearAttentionLayer(d_model, nhead, dropout))
            self.layers.append(
                _FeedForwardBlock(d_model, dim_feedforward, dropout)
            )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = self.pos_encoder(inputs)
        for i in range(0, len(self.layers), 2):
            x = self.layers[i](x)
            x = self.layers[i + 1](x)
        return x


class _FeedForwardBlock(nn.Module):
    """Feed-forward block: Linear -> GELU -> Dropout -> Linear -> Add & Norm."""

    def __init__(self, d_model: int, dim_feedforward: int, dropout: float) -> None:
        super().__init__()
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x + self.dropout(self.linear2(torch.nn.functional.gelu(self.linear1(x)))))


# --- 2. Temporal subsampling + vanilla Transformer ---


class TemporalSubsampleTransformerEncoder(nn.Module):
    """Conv1d subsampling (stride 4) followed by vanilla Transformer. Reduces T by 4x."""

    SUBSAMPLE_STRIDE: int = 4
    SUBSAMPLE_KERNEL: int = 4

    def __init__(
        self,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.subsample = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=self.SUBSAMPLE_KERNEL,
            stride=self.SUBSAMPLE_STRIDE,
        )
        self.transformer = TransformerEncoderBlock(
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # inputs: (T, N, d_model)
        T, N, D = inputs.shape
        x = inputs.permute(1, 2, 0)  # (N, D, T)
        x = self.subsample(x)  # (N, D, T')
        x = x.permute(2, 0, 1)  # (T', N, D)
        return self.transformer(x)

    @staticmethod
    def emission_lengths(input_lengths: torch.Tensor) -> torch.Tensor:
        """Compute output lengths after stride-4 subsampling."""
        k = TemporalSubsampleTransformerEncoder.SUBSAMPLE_KERNEL
        s = TemporalSubsampleTransformerEncoder.SUBSAMPLE_STRIDE
        return (input_lengths - k) // s + 1


# --- 3. Flash Attention (PyTorch SDPA / memory-efficient) ---


class FlashAttentionTransformerEncoder(nn.Module):
    """Transformer encoder using scaled_dot_product_attention (Flash/memory-efficient backend)."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        self.layers = nn.ModuleList([
            _SDPAEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = self.pos_encoder(inputs)
        for layer in self.layers:
            x = layer(x)
        return x


class _SDPAEncoderLayer(nn.Module):
    """Transformer encoder layer using scaled_dot_product_attention (Flash when available)."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=False
        )
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # PyTorch 2.0+ MultiheadAttention uses SDPA internally (flash/memory_efficient when available)
        attn_out, _ = self.self_attn(x, x, x, need_weights=False)
        x = self.norm1(x + self.dropout(attn_out))
        ff = self.linear2(self.dropout(torch.nn.functional.gelu(self.linear1(x))))
        return self.norm2(x + self.dropout(ff))


# --- 4. Temporal Conv Net (TCN) + Conv subsampling blocks ---

from typing import Optional


class _TCNResidualBlock(nn.Module):
    """
    Residual TCN block that preserves sequence length.
    Input/Output: (T, N, C)
    """
    def __init__(
        self,
        channels: int,
        kernel_size: int = 5,
        dilation: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        assert kernel_size % 2 == 1, "Use odd kernel_size to preserve length cleanly."

        padding = (kernel_size - 1) // 2 * dilation

        self.conv1 = nn.Conv1d(
            channels, channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=padding,
        )
        self.conv2 = nn.Conv1d(
            channels, channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=padding,
        )

        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(channels)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (T, N, C) -> (N, C, T)
        residual = x
        y = x.permute(1, 2, 0)

        y = self.conv1(y)
        y = self.act(y)
        y = self.dropout(y)

        y = self.conv2(y)
        y = self.dropout(y)

        # back to (T, N, C)
        y = y.permute(2, 0, 1)

        # residual + norm over channels
        return self.norm(residual + y)


class TCNEncoder(nn.Module):
    """
    Stack of residual dilated conv blocks.
    Input/Output: (T, N, C)
    """
    def __init__(
        self,
        channels: int,
        num_layers: int = 8,
        kernel_size: int = 5,
        dropout: float = 0.1,
        dilation_base: int = 2,
        max_dilation: Optional[int] = None,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        dilation = 1
        for _ in range(num_layers):
            layers.append(_TCNResidualBlock(
                channels=channels,
                kernel_size=kernel_size,
                dilation=dilation,
                dropout=dropout,
            ))
            dilation *= dilation_base
            if max_dilation is not None:
                dilation = min(dilation, max_dilation)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConvSubsample1D(nn.Module):
    """
    Temporal subsampling conv over time dimension.
    Input:  (T, N, C)
    Output: (T', N, C_out)   (often C_out == C)
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 4,
        stride: int = 4,
    ) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.conv = nn.Conv1d(
            in_channels, out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (T, N, C) -> (N, C, T)
        x = x.permute(1, 2, 0)
        x = self.conv(x)          # (N, C_out, T')
        x = x.permute(2, 0, 1)    # (T', N, C_out)
        return x

    def emission_lengths(self, input_lengths: torch.Tensor) -> torch.Tensor:
        # For Conv1d with padding=0:
        # L_out = floor((L_in - k)/s) + 1
        k = self.kernel_size
        s = self.stride
        return (input_lengths - k) // s + 1