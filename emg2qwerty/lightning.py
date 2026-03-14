# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytorch_lightning as pl
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader
from torchmetrics import MetricCollection

from emg2qwerty import utils
from emg2qwerty.charset import charset
from emg2qwerty.data import LabelData, WindowedEMGDataset
from emg2qwerty.metrics import CharacterErrorRates
from emg2qwerty.modules import (
    FlashAttentionTransformerEncoder,
    LinearAttentionEncoder,
    MultiBandRotationInvariantMLP,
    SpectrogramNorm,
    TDSConvEncoder,
    TemporalSubsampleTransformerEncoder,
    TCNEncoder,             
    ConvSubsample1D,  
)
from emg2qwerty.transforms import Transform

# Chunk size for chunked encoding when T > chunk_size. Match train window so train/val are unchanged.
DEFAULT_CHUNK_SIZE = 8000


class WindowedEMGDataModule(pl.LightningDataModule):
    def __init__(
        self,
        window_length: int,
        padding: tuple[int, int],
        batch_size: int,
        num_workers: int,
        train_sessions: Sequence[Path],
        val_sessions: Sequence[Path],
        test_sessions: Sequence[Path],
        train_transform: Transform[np.ndarray, torch.Tensor],
        val_transform: Transform[np.ndarray, torch.Tensor],
        test_transform: Transform[np.ndarray, torch.Tensor],
    ) -> None:
        super().__init__()

        self.window_length = window_length
        self.padding = padding

        self.batch_size = batch_size
        self.num_workers = num_workers

        self.train_sessions = train_sessions
        self.val_sessions = val_sessions
        self.test_sessions = test_sessions

        self.train_transform = train_transform
        self.val_transform = val_transform
        self.test_transform = test_transform

    def setup(self, stage: str | None = None) -> None:
        self.train_dataset = ConcatDataset(
            [
                WindowedEMGDataset(
                    hdf5_path,
                    transform=self.train_transform,
                    window_length=self.window_length,
                    padding=self.padding,
                    jitter=True,
                )
                for hdf5_path in self.train_sessions
            ]
        )
        self.val_dataset = ConcatDataset(
            [
                WindowedEMGDataset(
                    hdf5_path,
                    transform=self.val_transform,
                    window_length=self.window_length,
                    padding=self.padding,
                    jitter=False,
                )
                for hdf5_path in self.val_sessions
            ]
        )
        self.test_dataset = ConcatDataset(
            [
                WindowedEMGDataset(
                    hdf5_path,
                    transform=self.test_transform,
                    # Feed the entire session at once without windowing/padding
                    # at test time for more realism
                    window_length=None,
                    padding=(0, 0),
                    jitter=False,
                )
                for hdf5_path in self.test_sessions
            ]
        )

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=WindowedEMGDataset.collate,
            pin_memory=True,
            persistent_workers=True,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=WindowedEMGDataset.collate,
            pin_memory=True,
            persistent_workers=True,
        )

    def test_dataloader(self) -> DataLoader:
        # Test dataset does not involve windowing and entire sessions are
        # fed at once. Limit batch size to 1 to fit within GPU memory and
        # avoid any influence of padding (while collating multiple batch items)
        # in test scores.
        return DataLoader(
            self.test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=WindowedEMGDataset.collate,
            pin_memory=True,
            persistent_workers=True,
        )


class WindowedEMGDataModuleForTransformer(WindowedEMGDataModule):
    """DataModule for transformer-based models (e.g. FlashAttention, Subsample, LinearAttention).

    Overrides test dataset and dataloader so test uses the same windowing as train/val.
    Transformers rely on positional encodings trained on fixed window lengths; feeding
    full sessions at test time causes out-of-distribution sequence lengths and very high
    test CER. RNN/TDS/TCN etc. do not need this and should use WindowedEMGDataModule.

    Use this datamodule for "windowed test" (sliced windows at test). To use "unsliced"
    test (full session) with in-transformer chunking instead, use WindowedEMGDataModule
    in the config; the transformer will then chunk (with optional overlap) when T > chunk_size.
    """

    def setup(self, stage: str | None = None) -> None:
        super().setup(stage)
        # Replace test_dataset with windowed version (same as val) so transformer
        # sees same sequence lengths at test as during train/val.
        self.test_dataset = ConcatDataset(
            [
                WindowedEMGDataset(
                    hdf5_path,
                    transform=self.test_transform,
                    window_length=self.window_length,
                    padding=self.padding,
                    jitter=False,
                )
                for hdf5_path in self.test_sessions
            ]
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=WindowedEMGDataset.collate,
            pin_memory=True,
            persistent_workers=True,
        )


class TDSConvCTCModule(pl.LightningModule):
    NUM_BANDS: ClassVar[int] = 2
    ELECTRODE_CHANNELS: ClassVar[int] = 16

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        block_channels: Sequence[int],
        kernel_width: int,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        num_features = self.NUM_BANDS * mlp_features[-1]

        # Model
        # inputs: (T, N, bands=2, electrode_channels=16, freq)
        self.model = nn.Sequential(
            # (T, N, bands=2, C=16, freq)
            SpectrogramNorm(channels=self.NUM_BANDS * self.ELECTRODE_CHANNELS),
            # (T, N, bands=2, mlp_features[-1])
            MultiBandRotationInvariantMLP(
                in_features=in_features,
                mlp_features=mlp_features,
                num_bands=self.NUM_BANDS,
            ),
            # (T, N, num_features)
            nn.Flatten(start_dim=2),
            TDSConvEncoder(
                num_features=num_features,
                block_channels=block_channels,
                kernel_width=kernel_width,
            ),
            # (T, N, num_classes)
            nn.Linear(num_features, charset().num_classes),
            nn.LogSoftmax(dim=-1),
        )

        # Criterion
        self.ctc_loss = nn.CTCLoss(blank=charset().null_class)

        # Decoder
        self.decoder = instantiate(decoder)

        # Metrics
        metrics = MetricCollection([CharacterErrorRates()])
        self.metrics = nn.ModuleDict(
            {
                f"{phase}_metrics": metrics.clone(prefix=f"{phase}/")
                for phase in ["train", "val", "test"]
            }
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.model(inputs)

    def _step(
        self, phase: str, batch: dict[str, torch.Tensor], *args, **kwargs
    ) -> torch.Tensor:
        inputs = batch["inputs"]
        targets = batch["targets"]
        input_lengths = batch["input_lengths"]
        target_lengths = batch["target_lengths"]
        N = len(input_lengths)  # batch_size

        emissions = self.forward(inputs)

        # Shrink input lengths by an amount equivalent to the conv encoder's
        # temporal receptive field to compute output activation lengths for CTCLoss.
        # NOTE: This assumes the encoder doesn't perform any temporal downsampling
        # such as by striding.
        T_diff = inputs.shape[0] - emissions.shape[0]
        emission_lengths = input_lengths - T_diff

        loss = self.ctc_loss(
            log_probs=emissions,  # (T, N, num_classes)
            targets=targets.transpose(0, 1),  # (T, N) -> (N, T)
            input_lengths=emission_lengths,  # (N,)
            target_lengths=target_lengths,  # (N,)
        )

        # Decode emissions
        predictions = self.decoder.decode_batch(
            emissions=emissions.detach().cpu().numpy(),
            emission_lengths=emission_lengths.detach().cpu().numpy(),
        )

        # Update metrics
        metrics = self.metrics[f"{phase}_metrics"]
        targets = targets.detach().cpu().numpy()
        target_lengths = target_lengths.detach().cpu().numpy()
        for i in range(N):
            # Unpad targets (T, N) for batch entry
            target = LabelData.from_labels(targets[: target_lengths[i], i])
            metrics.update(prediction=predictions[i], target=target)

        self.log(f"{phase}/loss", loss, batch_size=N, sync_dist=True)
        return loss

    def _epoch_end(self, phase: str) -> None:
        metrics = self.metrics[f"{phase}_metrics"]
        self.log_dict(metrics.compute(), sync_dist=True)
        metrics.reset()

    def training_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("train", *args, **kwargs)

    def validation_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("val", *args, **kwargs)

    def test_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("test", *args, **kwargs)

    def on_train_epoch_end(self) -> None:
        self._epoch_end("train")

    def on_validation_epoch_end(self) -> None:
        self._epoch_end("val")

    def on_test_epoch_end(self) -> None:
        self._epoch_end("test")

    def configure_optimizers(self) -> dict[str, Any]:
        return utils.instantiate_optimizer_and_scheduler(
            self.parameters(),
            optimizer_config=self.hparams.optimizer,
            lr_scheduler_config=self.hparams.lr_scheduler,
        )


class _CTCModuleBase(pl.LightningModule):
    """Base with shared CTC logic. Subclasses implement model and _get_emission_lengths."""

    NUM_BANDS: ClassVar[int] = 2
    ELECTRODE_CHANNELS: ClassVar[int] = 16

    def _get_emission_lengths(
        self,
        inputs: torch.Tensor,
        emissions: torch.Tensor,
        input_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Default: uniform reduction (T_diff applied to all sequences)."""
        T_diff = inputs.shape[0] - emissions.shape[0]
        return input_lengths - T_diff

    def get_emissions_and_lengths(
        self,
        inputs: torch.Tensor,
        input_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (emissions, emission_lengths). Subclasses may override for chunked encoding."""
        emissions = self.forward(inputs)
        emission_lengths = self._get_emission_lengths(
            inputs, emissions, input_lengths
        )
        return emissions, emission_lengths

    def _epoch_end(self, phase: str) -> None:
        metrics = self.metrics[f"{phase}_metrics"]
        self.log_dict(metrics.compute(), sync_dist=True)
        metrics.reset()

    def training_step(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        return self._step("train", *args, **kwargs)

    def validation_step(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        return self._step("val", *args, **kwargs)

    def test_step(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        return self._step("test", *args, **kwargs)

    def on_train_epoch_end(self) -> None:
        self._epoch_end("train")

    def on_validation_epoch_end(self) -> None:
        self._epoch_end("val")

    def on_test_epoch_end(self) -> None:
        self._epoch_end("test")

    def configure_optimizers(self) -> dict[str, Any]:
        return utils.instantiate_optimizer_and_scheduler(
            self.parameters(),
            optimizer_config=self.hparams.optimizer,
            lr_scheduler_config=self.hparams.lr_scheduler,
        )


class LinearAttentionCTCModule(_CTCModuleBase):
    """CTC module with kernel-based linear attention encoder. O(T) complexity.

    When input length T <= chunk_size, runs a single forward. When T > chunk_size
    (e.g. full session at test time), splits input into windows of chunk_size,
    runs forward on each window, and concatenates emissions so position encodings
    stay in-distribution. Set chunk_size to match the datamodule window length
    in feature time steps.
    """

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        d_model: int,
        nhead: int,
        num_encoder_layers: int,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        chunk_size: int | None = DEFAULT_CHUNK_SIZE,
        chunk_stride: int | None = None,
        optimizer: DictConfig | None = None,
        lr_scheduler: DictConfig | None = None,
        decoder: DictConfig | None = None,
    ) -> None:
        super().__init__()
        self.chunk_size = chunk_size
        self.chunk_stride = chunk_stride
        self.save_hyperparameters()

        num_features = self.NUM_BANDS * mlp_features[-1]
        self.frontend = nn.Sequential(
            SpectrogramNorm(channels=self.NUM_BANDS * self.ELECTRODE_CHANNELS),
            MultiBandRotationInvariantMLP(
                in_features=in_features,
                mlp_features=mlp_features,
                num_bands=self.NUM_BANDS,
            ),
            nn.Flatten(start_dim=2),
        )
        self.in_proj = nn.Linear(num_features, d_model)
        self.encoder = LinearAttentionEncoder(
            d_model=d_model,
            nhead=nhead,
            num_layers=num_encoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )
        self.head = nn.Sequential(
            nn.Linear(d_model, charset().num_classes),
            nn.LogSoftmax(dim=-1),
        )

        self.ctc_loss = nn.CTCLoss(blank=charset().null_class)
        self.decoder = instantiate(decoder)
        metrics = MetricCollection([CharacterErrorRates()])
        self.metrics = nn.ModuleDict(
            {
                f"{phase}_metrics": metrics.clone(prefix=f"{phase}/")
                for phase in ["train", "val", "test"]
            }
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = self.frontend(inputs)
        x = self.in_proj(x)
        x = self.encoder(x)
        return self.head(x)

    def get_emissions_and_lengths(
        self,
        inputs: torch.Tensor,
        input_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        T, N = inputs.shape[0], inputs.shape[1]
        if self.chunk_size is None or T <= self.chunk_size:
            return super().get_emissions_and_lengths(inputs, input_lengths)
        chunk_size = self.chunk_size
        stride = self.chunk_stride if self.chunk_stride is not None else chunk_size
        num_classes = charset().num_classes
        if stride >= chunk_size:
            # No overlap: concat chunks as before
            chunks = []
            for start in range(0, T, stride):
                end = min(start + chunk_size, T)
                chunk = inputs[start:end]
                chunk_emissions = self.forward(chunk)
                chunks.append(chunk_emissions)
            emissions = torch.cat(chunks, dim=0)
        else:
            # Overlapping chunks: merge by averaging log-probs in overlap regions
            emissions_full = torch.zeros(
                T, N, num_classes, device=inputs.device, dtype=inputs.dtype
            )
            count = torch.zeros(T, N, device=inputs.device, dtype=torch.float)
            for start in range(0, T, stride):
                end = min(start + chunk_size, T)
                chunk = inputs[start:end]
                chunk_emissions = self.forward(chunk)  # (end-start, N, C)
                emissions_full[start:end] = emissions_full[start:end] + chunk_emissions
                count[start:end] = count[start:end] + 1
            emissions = emissions_full / count.clamp(min=1)
        emission_lengths = input_lengths.clone()
        return emissions, emission_lengths

    def _step(
        self,
        phase: str,
        batch: dict[str, torch.Tensor],
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        inputs = batch["inputs"]
        targets = batch["targets"]
        input_lengths = batch["input_lengths"]
        target_lengths = batch["target_lengths"]
        N = len(input_lengths)

        emissions, emission_lengths = self.get_emissions_and_lengths(
            inputs, input_lengths
        )

        loss = self.ctc_loss(
            log_probs=emissions,
            targets=targets.transpose(0, 1),
            input_lengths=emission_lengths,
            target_lengths=target_lengths,
        )

        predictions = self.decoder.decode_batch(
            emissions=emissions.detach().cpu().numpy(),
            emission_lengths=emission_lengths.detach().cpu().numpy(),
        )

        metrics = self.metrics[f"{phase}_metrics"]
        targets_np = targets.detach().cpu().numpy()
        target_lengths_np = target_lengths.detach().cpu().numpy()
        for i in range(N):
            target = LabelData.from_labels(targets_np[: target_lengths_np[i], i])
            metrics.update(prediction=predictions[i], target=target)

        self.log(f"{phase}/loss", loss, batch_size=N, sync_dist=True)
        return loss


class SubsampleTransformerCTCModule(_CTCModuleBase):
    """CTC module with temporal subsampling (stride 4) + vanilla Transformer.

    When input length T <= chunk_size, runs a single forward. When T > chunk_size
    (e.g. full session at test time), processes in windows of chunk_size and
    concatenates emissions. Set chunk_size to match the datamodule window length
    in feature time steps so position encodings stay in-distribution.
    """

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        d_model: int,
        nhead: int,
        num_encoder_layers: int,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        chunk_size: int | None = DEFAULT_CHUNK_SIZE,
        chunk_stride: int | None = None,
        optimizer: DictConfig | None = None,
        lr_scheduler: DictConfig | None = None,
        decoder: DictConfig | None = None,
    ) -> None:
        super().__init__()
        self.chunk_size = chunk_size
        self.chunk_stride = chunk_stride
        self.save_hyperparameters()

        num_features = self.NUM_BANDS * mlp_features[-1]
        self.frontend = nn.Sequential(
            SpectrogramNorm(channels=self.NUM_BANDS * self.ELECTRODE_CHANNELS),
            MultiBandRotationInvariantMLP(
                in_features=in_features,
                mlp_features=mlp_features,
                num_bands=self.NUM_BANDS,
            ),
            nn.Flatten(start_dim=2),
        )
        self.in_proj = nn.Linear(num_features, d_model)
        self.encoder = TemporalSubsampleTransformerEncoder(
            d_model=d_model,
            nhead=nhead,
            num_layers=num_encoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )

        self.head = nn.Sequential(
            nn.Linear(d_model, charset().num_classes),
            nn.LogSoftmax(dim=-1),
        )

        self.ctc_loss = nn.CTCLoss(blank=charset().null_class)
        self.decoder = instantiate(decoder)
        metrics = MetricCollection([CharacterErrorRates()])
        self.metrics = nn.ModuleDict(
            {
                f"{phase}_metrics": metrics.clone(prefix=f"{phase}/")
                for phase in ["train", "val", "test"]
            }
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = self.frontend(inputs)
        x = self.in_proj(x)
        x = self.encoder(x)
        return self.head(x)

    def _get_emission_lengths(
        self,
        inputs: torch.Tensor,
        emissions: torch.Tensor,
        input_lengths: torch.Tensor,
    ) -> torch.Tensor:
        return TemporalSubsampleTransformerEncoder.emission_lengths(
            input_lengths
        )

    def get_emissions_and_lengths(
        self,
        inputs: torch.Tensor,
        input_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        T, N = inputs.shape[0], inputs.shape[1]
        if self.chunk_size is None or T <= self.chunk_size:
            return super().get_emissions_and_lengths(inputs, input_lengths)
        chunk_size = self.chunk_size
        stride = self.chunk_stride if self.chunk_stride is not None else chunk_size
        num_classes = charset().num_classes
        out_T = TemporalSubsampleTransformerEncoder.emission_lengths(
            torch.tensor([T], device=inputs.device, dtype=torch.int64)
        ).item()
        if stride >= chunk_size:
            # No overlap: concat chunks as before
            chunks = []
            for start in range(0, T, stride):
                end = min(start + chunk_size, T)
                chunk = inputs[start:end]
                chunk_emissions = self.forward(chunk)
                chunks.append(chunk_emissions)
            emissions = torch.cat(chunks, dim=0)
            emission_lengths_list = []
            for i in range(N):
                total = 0
                pos = 0
                while pos < input_lengths[i].item():
                    chunk_len = min(chunk_size, input_lengths[i].item() - pos)
                    if chunk_len > 0:
                        one = TemporalSubsampleTransformerEncoder.emission_lengths(
                            torch.tensor([chunk_len], device=input_lengths.device)
                        )
                        total += one.item()
                    pos += chunk_size
                emission_lengths_list.append(total)
            emission_lengths = torch.tensor(
                emission_lengths_list,
                device=input_lengths.device,
                dtype=input_lengths.dtype,
            )
        else:
            # Overlapping chunks: merge by averaging log-probs in overlap regions
            emissions_full = torch.zeros(
                out_T, N, num_classes, device=inputs.device, dtype=inputs.dtype
            )
            count = torch.zeros(out_T, N, device=inputs.device, dtype=torch.float)
            for start in range(0, T, stride):
                end = min(start + chunk_size, T)
                chunk = inputs[start:end]
                chunk_emissions = self.forward(chunk)  # (out_len, N, C)
                chunk_len = end - start
                out_len = TemporalSubsampleTransformerEncoder.emission_lengths(
                    torch.tensor([chunk_len], device=inputs.device)
                ).item()
                full_out_start = start // 4
                emissions_full[full_out_start : full_out_start + out_len] = (
                    emissions_full[full_out_start : full_out_start + out_len]
                    + chunk_emissions
                )
                count[full_out_start : full_out_start + out_len] = (
                    count[full_out_start : full_out_start + out_len] + 1
                )
            emissions = emissions_full / count.clamp(min=1)
            emission_lengths = TemporalSubsampleTransformerEncoder.emission_lengths(
                input_lengths
            )
        return emissions, emission_lengths

    def _step(
        self,
        phase: str,
        batch: dict[str, torch.Tensor],
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        inputs = batch["inputs"]
        targets = batch["targets"]
        input_lengths = batch["input_lengths"]
        target_lengths = batch["target_lengths"]
        N = len(input_lengths)

        emissions, emission_lengths = self.get_emissions_and_lengths(
            inputs, input_lengths
        )

        loss = self.ctc_loss(
            log_probs=emissions,
            targets=targets.transpose(0, 1),
            input_lengths=emission_lengths,
            target_lengths=target_lengths,
        )

        predictions = self.decoder.decode_batch(
            emissions=emissions.detach().cpu().numpy(),
            emission_lengths=emission_lengths.detach().cpu().numpy(),
        )

        metrics = self.metrics[f"{phase}_metrics"]
        targets_np = targets.detach().cpu().numpy()
        target_lengths_np = target_lengths.detach().cpu().numpy()
        for i in range(N):
            target = LabelData.from_labels(targets_np[: target_lengths_np[i], i])
            metrics.update(prediction=predictions[i], target=target)

        self.log(f"{phase}/loss", loss, batch_size=N, sync_dist=True)
        return loss


class FlashAttentionCTCModule(_CTCModuleBase):
    """CTC module with Flash/memory-efficient attention via PyTorch SDPA.

    When input length T <= chunk_size, runs a single forward. When T > chunk_size
    (e.g. full session at test time), processes in windows of chunk_size and
    concatenates emissions so position encodings stay in-distribution. Set
    chunk_size to match the datamodule window length in feature time steps.
    """

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        d_model: int,
        nhead: int,
        num_encoder_layers: int,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        chunk_size: int | None = DEFAULT_CHUNK_SIZE,
        chunk_stride: int | None = None,
        optimizer: DictConfig | None = None,
        lr_scheduler: DictConfig | None = None,
        decoder: DictConfig | None = None,
    ) -> None:
        super().__init__()
        self.chunk_size = chunk_size
        self.chunk_stride = chunk_stride
        self.save_hyperparameters()

        num_features = self.NUM_BANDS * mlp_features[-1]
        self.frontend = nn.Sequential(
            SpectrogramNorm(channels=self.NUM_BANDS * self.ELECTRODE_CHANNELS),
            MultiBandRotationInvariantMLP(
                in_features=in_features,
                mlp_features=mlp_features,
                num_bands=self.NUM_BANDS,
            ),
            nn.Flatten(start_dim=2),
        )
        self.in_proj = nn.Linear(num_features, d_model)
        self.encoder = FlashAttentionTransformerEncoder(
            d_model=d_model,
            nhead=nhead,
            num_layers=num_encoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )

        self.head = nn.Sequential(
            nn.Linear(d_model, charset().num_classes),
            nn.LogSoftmax(dim=-1),
        )

        self.ctc_loss = nn.CTCLoss(blank=charset().null_class)
        self.decoder = instantiate(decoder)
        metrics = MetricCollection([CharacterErrorRates()])
        self.metrics = nn.ModuleDict(
            {
                f"{phase}_metrics": metrics.clone(prefix=f"{phase}/")
                for phase in ["train", "val", "test"]
            }
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = self.frontend(inputs)
        x = self.in_proj(x)
        x = self.encoder(x)
        return self.head(x)

    def get_emissions_and_lengths(
        self,
        inputs: torch.Tensor,
        input_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        T, N = inputs.shape[0], inputs.shape[1]
        if self.chunk_size is None or T <= self.chunk_size:
            return super().get_emissions_and_lengths(inputs, input_lengths)
        chunk_size = self.chunk_size
        stride = self.chunk_stride if self.chunk_stride is not None else chunk_size
        num_classes = charset().num_classes
        if stride >= chunk_size:
            # No overlap: concat chunks as before
            chunks = []
            for start in range(0, T, stride):
                end = min(start + chunk_size, T)
                chunk = inputs[start:end]
                chunk_emissions = self.forward(chunk)
                chunks.append(chunk_emissions)
            emissions = torch.cat(chunks, dim=0)
        else:
            # Overlapping chunks: merge by averaging log-probs in overlap regions
            emissions_full = torch.zeros(
                T, N, num_classes, device=inputs.device, dtype=inputs.dtype
            )
            count = torch.zeros(T, N, device=inputs.device, dtype=torch.float)
            for start in range(0, T, stride):
                end = min(start + chunk_size, T)
                chunk = inputs[start:end]
                chunk_emissions = self.forward(chunk)  # (end-start, N, C)
                emissions_full[start:end] = emissions_full[start:end] + chunk_emissions
                count[start:end] = count[start:end] + 1
            emissions = emissions_full / count.clamp(min=1)
        emission_lengths = input_lengths.clone()
        return emissions, emission_lengths

    def _step(
        self,
        phase: str,
        batch: dict[str, torch.Tensor],
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        inputs = batch["inputs"]
        targets = batch["targets"]
        input_lengths = batch["input_lengths"]
        target_lengths = batch["target_lengths"]
        N = len(input_lengths)

        emissions, emission_lengths = self.get_emissions_and_lengths(
            inputs, input_lengths
        )

        loss = self.ctc_loss(
            log_probs=emissions,
            targets=targets.transpose(0, 1),
            input_lengths=emission_lengths,
            target_lengths=target_lengths,
        )

        predictions = self.decoder.decode_batch(
            emissions=emissions.detach().cpu().numpy(),
            emission_lengths=emission_lengths.detach().cpu().numpy(),
        )

        metrics = self.metrics[f"{phase}_metrics"]
        targets_np = targets.detach().cpu().numpy()
        target_lengths_np = target_lengths.detach().cpu().numpy()
        for i in range(N):
            target = LabelData.from_labels(targets_np[: target_lengths_np[i], i])
            metrics.update(prediction=predictions[i], target=target)

        self.log(f"{phase}/loss", loss, batch_size=N, sync_dist=True)
        return loss


class BiLSTMCTCModule(_CTCModuleBase):
    """CTC module with (Bi)LSTM encoder."""

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        hidden_size: int = 256,
        num_layers: int = 3,
        dropout: float = 0.1,
        bidirectional: bool = True,
        optimizer: DictConfig | None = None,
        lr_scheduler: DictConfig | None = None,
        decoder: DictConfig | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        num_features = self.NUM_BANDS * mlp_features[-1]

        # Same frontend as your transformer modules
        self.frontend = nn.Sequential(
            SpectrogramNorm(channels=self.NUM_BANDS * self.ELECTRODE_CHANNELS),
            MultiBandRotationInvariantMLP(
                in_features=in_features,
                mlp_features=mlp_features,
                num_bands=self.NUM_BANDS,
            ),
            nn.Flatten(start_dim=2),  # (T, N, num_features)
        )

        # LSTM expects (T, N, input_size) when batch_first=False
        self.rnn = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
            batch_first=False,
        )

        rnn_out_dim = hidden_size * (2 if bidirectional else 1)

        self.head = nn.Sequential(
            nn.Linear(rnn_out_dim, charset().num_classes),
            nn.LogSoftmax(dim=-1),
        )

        self.ctc_loss = nn.CTCLoss(blank=charset().null_class)
        self.decoder = instantiate(decoder)

        metrics = MetricCollection([CharacterErrorRates()])
        self.metrics = nn.ModuleDict(
            {
                f"{phase}_metrics": metrics.clone(prefix=f"{phase}/")
                for phase in ["train", "val", "test"]
            }
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = self.frontend(inputs)  # (T, N, num_features)
        x, _ = self.rnn(x)         # (T, N, rnn_out_dim)
        return self.head(x)        # (T, N, num_classes)

    def _step(
        self,
        phase: str,
        batch: dict[str, torch.Tensor],
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        inputs = batch["inputs"]
        targets = batch["targets"]
        input_lengths = batch["input_lengths"]
        target_lengths = batch["target_lengths"]
        N = len(input_lengths)

        emissions = self.forward(inputs)

        # No temporal downsampling here, so lengths should match.
        # (If your frontend ever changes T, fallback to T_diff like other modules.)
        T_diff = inputs.shape[0] - emissions.shape[0]
        emission_lengths = input_lengths - T_diff

        loss = self.ctc_loss(
            log_probs=emissions,
            targets=targets.transpose(0, 1),
            input_lengths=emission_lengths,
            target_lengths=target_lengths,
        )

        predictions = self.decoder.decode_batch(
            emissions=emissions.detach().cpu().numpy(),
            emission_lengths=emission_lengths.detach().cpu().numpy(),
        )

        metrics = self.metrics[f"{phase}_metrics"]
        targets_np = targets.detach().cpu().numpy()
        target_lengths_np = target_lengths.detach().cpu().numpy()
        for i in range(N):
            target = LabelData.from_labels(targets_np[: target_lengths_np[i], i])
            metrics.update(prediction=predictions[i], target=target)

        self.log(f"{phase}/loss", loss, batch_size=N, sync_dist=True)
        return loss


class TCNCTCModule(_CTCModuleBase):
    """CTC module with TCN (dilated temporal conv) encoder."""

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        d_model: int = 256,
        num_layers: int = 8,
        kernel_size: int = 5,
        dropout: float = 0.1,
        dilation_base: int = 2,
        max_dilation: int | None = None,
        optimizer: DictConfig | None = None,
        lr_scheduler: DictConfig | None = None,
        decoder: DictConfig | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        num_features = self.NUM_BANDS * mlp_features[-1]

        self.frontend = nn.Sequential(
            SpectrogramNorm(channels=self.NUM_BANDS * self.ELECTRODE_CHANNELS),
            MultiBandRotationInvariantMLP(
                in_features=in_features,
                mlp_features=mlp_features,
                num_bands=self.NUM_BANDS,
            ),
            nn.Flatten(start_dim=2),  # (T, N, num_features)
        )

        self.in_proj = nn.Linear(num_features, d_model)

        self.encoder = TCNEncoder(
            channels=d_model,
            num_layers=num_layers,
            kernel_size=kernel_size,
            dropout=dropout,
            dilation_base=dilation_base,
            max_dilation=max_dilation,
        )

        self.head = nn.Sequential(
            nn.Linear(d_model, charset().num_classes),
            nn.LogSoftmax(dim=-1),
        )

        self.ctc_loss = nn.CTCLoss(blank=charset().null_class)
        self.decoder = instantiate(decoder)

        metrics = MetricCollection([CharacterErrorRates()])
        self.metrics = nn.ModuleDict(
            {f"{p}_metrics": metrics.clone(prefix=f"{p}/") for p in ["train", "val", "test"]}
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = self.frontend(inputs)
        x = self.in_proj(x)
        x = self.encoder(x)
        return self.head(x)

    def _step(self, phase: str, batch: dict[str, torch.Tensor], *args: Any, **kwargs: Any) -> torch.Tensor:
        inputs = batch["inputs"]
        targets = batch["targets"]
        input_lengths = batch["input_lengths"]
        target_lengths = batch["target_lengths"]
        N = len(input_lengths)

        emissions = self.forward(inputs)

        # No downsampling: lengths should match (T_diff typically 0)
        T_diff = inputs.shape[0] - emissions.shape[0]
        emission_lengths = input_lengths - T_diff

        loss = self.ctc_loss(
            log_probs=emissions,
            targets=targets.transpose(0, 1),
            input_lengths=emission_lengths,
            target_lengths=target_lengths,
        )

        preds = self.decoder.decode_batch(
            emissions=emissions.detach().cpu().numpy(),
            emission_lengths=emission_lengths.detach().cpu().numpy(),
        )

        metrics = self.metrics[f"{phase}_metrics"]
        targets_np = targets.detach().cpu().numpy()
        target_lengths_np = target_lengths.detach().cpu().numpy()
        for i in range(N):
            tgt = LabelData.from_labels(targets_np[: target_lengths_np[i], i])
            metrics.update(prediction=preds[i], target=tgt)

        self.log(f"{phase}/loss", loss, batch_size=N, sync_dist=True)
        return loss


class ConvSubsampleBiLSTMCTCModule(_CTCModuleBase):
    """CTC module: frontend -> temporal conv subsampling -> (Bi)LSTM -> head."""

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        d_model: int = 256,
        subsample_kernel: int = 4,
        subsample_stride: int = 4,
        hidden_size: int = 256,
        num_layers: int = 3,
        dropout: float = 0.1,
        bidirectional: bool = True,
        debug_lengths: bool = False,
        optimizer: DictConfig | None = None,
        lr_scheduler: DictConfig | None = None,
        decoder: DictConfig | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.debug_lengths = debug_lengths  # set True temporarily

        num_features = self.NUM_BANDS * mlp_features[-1]

        self.frontend = nn.Sequential(
            SpectrogramNorm(channels=self.NUM_BANDS * self.ELECTRODE_CHANNELS),
            MultiBandRotationInvariantMLP(
                in_features=in_features,
                mlp_features=mlp_features,
                num_bands=self.NUM_BANDS,
            ),
            nn.Flatten(start_dim=2),  # (T, N, num_features)
        )

        self.in_proj = nn.Linear(num_features, d_model)

        self.subsample = ConvSubsample1D(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=subsample_kernel,
            stride=subsample_stride,
        )

        self.rnn = nn.LSTM(
            input_size=d_model,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
            batch_first=False,
        )

        rnn_out = hidden_size * (2 if bidirectional else 1)
        self.head = nn.Sequential(
            nn.Linear(rnn_out, charset().num_classes),
            nn.LogSoftmax(dim=-1),
        )

        self.ctc_loss = nn.CTCLoss(blank=charset().null_class)
        self.decoder = instantiate(decoder)

        metrics = MetricCollection([CharacterErrorRates()])
        self.metrics = nn.ModuleDict(
            {f"{p}_metrics": metrics.clone(prefix=f"{p}/") for p in ["train", "val", "test"]}
        )

        

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = self.frontend(inputs)
        x = self.in_proj(x)
        x = self.subsample(x)
        x, _ = self.rnn(x)
        emissions = self.head(x)
        return emissions

    def _get_emission_lengths(self, inputs: torch.Tensor, emissions: torch.Tensor, input_lengths: torch.Tensor) -> torch.Tensor:
        # lengths after subsampling conv
        return self.subsample.emission_lengths(input_lengths)

    def _step(self, phase: str, batch: dict[str, torch.Tensor], *args: Any, **kwargs: Any) -> torch.Tensor:
        inputs = batch["inputs"]
        targets = batch["targets"]
        input_lengths = batch["input_lengths"]
        target_lengths = batch["target_lengths"]
        N = len(input_lengths)

        emissions = self.forward(inputs)
        emission_lengths = self._get_emission_lengths(inputs, emissions, input_lengths)

        if self.debug_lengths and self.global_step % 200 == 0 and phase == "train":
            # Move to CPU for printing
            il = input_lengths.detach().cpu()
            el = emission_lengths.detach().cpu()
            tl = target_lengths.detach().cpu()

            print(
                f"[len debug step={self.global_step}] "
                f"in(min/mean/max)={il.min().item()}/{il.float().mean().item():.1f}/{il.max().item()} | "
                f"em(min/mean/max)={el.min().item()}/{el.float().mean().item():.1f}/{el.max().item()} | "
                f"tgt(min/mean/max)={tl.min().item()}/{tl.float().mean().item():.1f}/{tl.max().item()} | "
                f"min(em - tgt)={(el - tl).min().item()}"
            )

        loss = self.ctc_loss(
            log_probs=emissions,
            targets=targets.transpose(0, 1),
            input_lengths=emission_lengths,
            target_lengths=target_lengths,
        )

        preds = self.decoder.decode_batch(
            emissions=emissions.detach().cpu().numpy(),
            emission_lengths=emission_lengths.detach().cpu().numpy(),
        )

        metrics = self.metrics[f"{phase}_metrics"]
        targets_np = targets.detach().cpu().numpy()
        target_lengths_np = target_lengths.detach().cpu().numpy()
        for i in range(N):
            tgt = LabelData.from_labels(targets_np[: target_lengths_np[i], i])
            metrics.update(prediction=preds[i], target=tgt)

        self.log(f"{phase}/loss", loss, batch_size=N, sync_dist=True)
        return loss


class BiGRUCTCModule(_CTCModuleBase):
    """CTC module with (Bi)GRU encoder (lighter than LSTM)."""

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        hidden_size: int = 256,
        num_layers: int = 3,
        dropout: float = 0.1,
        bidirectional: bool = True,
        optimizer: DictConfig | None = None,
        lr_scheduler: DictConfig | None = None,
        decoder: DictConfig | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        num_features = self.NUM_BANDS * mlp_features[-1]

        self.frontend = nn.Sequential(
            SpectrogramNorm(channels=self.NUM_BANDS * self.ELECTRODE_CHANNELS),
            MultiBandRotationInvariantMLP(
                in_features=in_features,
                mlp_features=mlp_features,
                num_bands=self.NUM_BANDS,
            ),
            nn.Flatten(start_dim=2),
        )

        self.rnn = nn.GRU(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
            batch_first=False,
        )

        rnn_out_dim = hidden_size * (2 if bidirectional else 1)
        self.head = nn.Sequential(
            nn.Linear(rnn_out_dim, charset().num_classes),
            nn.LogSoftmax(dim=-1),
        )

        self.ctc_loss = nn.CTCLoss(blank=charset().null_class)
        self.decoder = instantiate(decoder)

        metrics = MetricCollection([CharacterErrorRates()])
        self.metrics = nn.ModuleDict(
            {
                f"{phase}_metrics": metrics.clone(prefix=f"{phase}/")
                for phase in ["train", "val", "test"]
            }
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = self.frontend(inputs)
        x, _ = self.rnn(x)
        return self.head(x)

    def _step(
        self,
        phase: str,
        batch: dict[str, torch.Tensor],
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        inputs = batch["inputs"]
        targets = batch["targets"]
        input_lengths = batch["input_lengths"]
        target_lengths = batch["target_lengths"]
        N = len(input_lengths)

        emissions = self.forward(inputs)
        T_diff = inputs.shape[0] - emissions.shape[0]
        emission_lengths = input_lengths - T_diff

        loss = self.ctc_loss(
            log_probs=emissions,
            targets=targets.transpose(0, 1),
            input_lengths=emission_lengths,
            target_lengths=target_lengths,
        )

        predictions = self.decoder.decode_batch(
            emissions=emissions.detach().cpu().numpy(),
            emission_lengths=emission_lengths.detach().cpu().numpy(),
        )

        metrics = self.metrics[f"{phase}_metrics"]
        targets_np = targets.detach().cpu().numpy()
        target_lengths_np = target_lengths.detach().cpu().numpy()
        for i in range(N):
            target = LabelData.from_labels(targets_np[: target_lengths_np[i], i])
            metrics.update(prediction=predictions[i], target=target)

        self.log(f"{phase}/loss", loss, batch_size=N, sync_dist=True)
        return loss