from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Sequence

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import Dataset

from src.text import normalize_text


PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


def tokenize(text: str) -> list[str]:
    """Tokenize conservatively at Vietnamese syllable boundaries."""
    return normalize_text(text).split()


def build_vocabulary(
    texts: Iterable[str], max_vocab: int = 30_000, min_frequency: int = 2
) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for text in texts:
        counts.update(tokenize(text))
    vocabulary = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for token, frequency in counts.most_common(max(0, max_vocab - len(vocabulary))):
        if frequency < min_frequency:
            break
        vocabulary[token] = len(vocabulary)
    return vocabulary


def encode_text(text: str, vocabulary: dict[str, int], max_length: int) -> list[int]:
    unknown = vocabulary[UNK_TOKEN]
    encoded = [vocabulary.get(token, unknown) for token in tokenize(text)][:max_length]
    return encoded or [unknown]


class SentimentDataset(Dataset):
    def __init__(
        self,
        texts: Sequence[str],
        labels: Sequence[int],
        vocabulary: dict[str, int],
        max_length: int,
    ) -> None:
        self.sequences = [encode_text(text, vocabulary, max_length) for text in texts]
        self.labels = [int(label) for label in labels]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[list[int], int]:
        return self.sequences[index], self.labels[index]


def collate_batch(
    batch: list[tuple[list[int], int]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sequences, labels = zip(*batch)
    lengths = torch.tensor([len(sequence) for sequence in sequences], dtype=torch.long)
    max_length = int(lengths.max())
    tokens = torch.zeros((len(sequences), max_length), dtype=torch.long)
    for row, sequence in enumerate(sequences):
        tokens[row, : len(sequence)] = torch.tensor(sequence, dtype=torch.long)
    return tokens, lengths, torch.tensor(labels, dtype=torch.long)


class TextCNN(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        channels: int = 128,
        kernel_sizes: tuple[int, ...] = (3, 4, 5),
        dropout: float = 0.35,
        num_classes: int = 3,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.convolutions = nn.ModuleList(
            nn.Conv1d(embedding_dim, channels, kernel_size) for kernel_size in kernel_sizes
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(channels * len(kernel_sizes), num_classes)

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        embedded = self.embedding(tokens).transpose(1, 2)
        features = []
        for convolution in self.convolutions:
            if embedded.size(2) < convolution.kernel_size[0]:
                padding = convolution.kernel_size[0] - embedded.size(2)
                convolved = torch.relu(convolution(torch.nn.functional.pad(embedded, (0, padding))))
            else:
                convolved = torch.relu(convolution(embedded))
            features.append(torch.max(convolved, dim=2).values)
        return self.classifier(self.dropout(torch.cat(features, dim=1)))


class BiLSTM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        hidden_dim: int = 128,
        dropout: float = 0.35,
        num_classes: int = 3,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.encoder = nn.LSTM(
            embedding_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(tokens)
        packed = pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (hidden, _) = self.encoder(packed)
        representation = torch.cat((hidden[-2], hidden[-1]), dim=1)
        return self.classifier(self.dropout(representation))


@dataclass(frozen=True)
class NeuralModelConfig:
    architecture: str
    vocab_size: int
    embedding_dim: int = 128
    hidden_dim: int = 128
    dropout: float = 0.35
    num_classes: int = 3


def create_model(config: NeuralModelConfig) -> nn.Module:
    if config.architecture == "cnn":
        return TextCNN(
            config.vocab_size,
            embedding_dim=config.embedding_dim,
            channels=config.hidden_dim,
            dropout=config.dropout,
            num_classes=config.num_classes,
        )
    if config.architecture == "bilstm":
        return BiLSTM(
            config.vocab_size,
            embedding_dim=config.embedding_dim,
            hidden_dim=config.hidden_dim,
            dropout=config.dropout,
            num_classes=config.num_classes,
        )
    raise ValueError(f"Kiến trúc không được hỗ trợ: {config.architecture}")


def load_neural_artifact(path: str | bytes | "os.PathLike[str]", device: torch.device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = NeuralModelConfig(**checkpoint["config"])
    model = create_model(config)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return model, checkpoint["vocabulary"], checkpoint["max_length"], config
