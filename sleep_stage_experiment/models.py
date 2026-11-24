"""Neural models for epoch-wise and context-aware sleep staging."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .data import N_CLASSES


def _same_pad_1d(x: torch.Tensor, kernel_size: int, stride: int) -> torch.Tensor:
    length = x.shape[-1]
    output_length = math.ceil(length / stride)
    total_padding = max((output_length - 1) * stride + kernel_size - length, 0)
    left = total_padding // 2
    right = total_padding - left
    return F.pad(x, (left, right))


def _same_max_pool(x: torch.Tensor, kernel_size: int, stride: int) -> torch.Tensor:
    length = x.shape[-1]
    output_length = math.ceil(length / stride)
    total_padding = max((output_length - 1) * stride + kernel_size - length, 0)
    left = total_padding // 2
    right = total_padding - left
    x = F.pad(x, (left, right), value=float("-inf"))
    return F.max_pool1d(x, kernel_size=kernel_size, stride=stride)


class TinySleepNetEncoder(nn.Module):
    """A compact PyTorch encoder following TinySleepNet's convolutional stem."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(1, 128, kernel_size=50, stride=6, bias=False)
        self.bn1 = nn.BatchNorm1d(128)
        self.dropout1 = nn.Dropout(p=0.5)
        self.convs = nn.ModuleList(
            [nn.Conv1d(128, 128, kernel_size=8, bias=False) for _ in range(3)]
        )
        self.bns = nn.ModuleList([nn.BatchNorm1d(128) for _ in range(3)])
        self.dropout2 = nn.Dropout(p=0.5)
        self.feature_dim = 128 * 16

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        # Input is [batch, 1, 3,000] for 30 seconds at 100 Hz.
        x = _same_pad_1d(signal, kernel_size=50, stride=6)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.dropout1(_same_max_pool(x, kernel_size=8, stride=8))
        for conv, batch_norm in zip(self.convs, self.bns):
            x = _same_pad_1d(x, kernel_size=8, stride=1)
            x = F.relu(batch_norm(conv(x)))
        x = _same_max_pool(x, kernel_size=4, stride=4)
        return self.dropout2(torch.flatten(x, start_dim=1))


class EpochClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = TinySleepNetEncoder()
        self.classifier = nn.Linear(self.encoder.feature_dim, N_CLASSES)

    def forward(self, signal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.encoder(signal)
        return self.classifier(features), features


class PositionalEncoding(nn.Module):
    def __init__(self, dimension: int, max_length: int = 501) -> None:
        super().__init__()
        positions = torch.arange(max_length, dtype=torch.float32).unsqueeze(1)
        scale = torch.exp(
            torch.arange(0, dimension, 2, dtype=torch.float32)
            * (-math.log(10000.0) / dimension)
        )
        encoding = torch.zeros(max_length, dimension)
        encoding[:, 0::2] = torch.sin(positions * scale)
        encoding[:, 1::2] = torch.cos(positions * scale[: encoding[:, 1::2].shape[1]])
        self.register_buffer("encoding", encoding.unsqueeze(0), persistent=False)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        return sequence + self.encoding[:, : sequence.shape[1]]


class ContextClassifier(nn.Module):
    """BiLSTM or Transformer classifier over cached epoch encoder features."""

    def __init__(self, feature_dim: int, kind: str, hidden_dim: int = 128) -> None:
        super().__init__()
        self.kind = kind
        self.input_projection = nn.Linear(feature_dim, hidden_dim)
        if kind == "bilstm":
            self.sequence_model = nn.LSTM(
                input_size=hidden_dim,
                hidden_size=hidden_dim // 2,
                num_layers=1,
                batch_first=True,
                bidirectional=True,
            )
        elif kind == "transformer":
            layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=4,
                dim_feedforward=hidden_dim * 2,
                dropout=0.1,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.position = PositionalEncoding(hidden_dim)
            self.sequence_model = nn.TransformerEncoder(layer, num_layers=1)
        else:
            raise ValueError(f"Unknown context model: {kind}")
        self.classifier = nn.Linear(hidden_dim, N_CLASSES)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        sequence = self.input_projection(features)
        if self.kind == "transformer":
            sequence = self.position(sequence)
        if self.kind == "bilstm":
            sequence, _ = self.sequence_model(sequence)
        else:
            sequence = self.sequence_model(sequence)
        return self.classifier(sequence[:, sequence.shape[1] // 2])


class FrozenRandomTransformer(nn.Module):
    """A frozen random Transformer applied to learned CNN features.

    The trained epoch classifier head is reused unchanged after the random
    feature transformation. No Transformer parameters are fitted.
    """

    def __init__(self, feature_dim: int, seed: int, hidden_dim: int = 128) -> None:
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.input_projection = nn.Linear(feature_dim, hidden_dim)
            self.position = PositionalEncoding(hidden_dim)
            layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=4,
                dim_feedforward=hidden_dim * 2,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.sequence_model = nn.TransformerEncoder(layer, num_layers=1)
            self.output_projection = nn.Linear(hidden_dim, feature_dim)
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        sequence = self.position(self.input_projection(features))
        transformed = self.sequence_model(sequence)
        center = features.shape[1] // 2
        return features[:, center] + self.output_projection(transformed[:, center])

