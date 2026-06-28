"""
Module 2: RNN-Based Text Generator
=====================================
Implement all classes below. Each docstring explains the architecture and
what the test suite will verify.

Search for "# TODO" to find every place you need to write code.
Do NOT change method signatures.
"""

import torch
import torch.nn as nn
from typing import Tuple, List, Optional


class CharLevelRNN(nn.Module):
    """
    Character-level RNN text generator.

    Architecture:
        Embedding(vocab_size, embed_dim)
        GRU(embed_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout)
        Linear(hidden_dim, vocab_size)

    Args:
        vocab_size  : number of unique characters in the vocabulary
        embed_dim   : embedding dimension (default 64)
        hidden_dim  : GRU hidden state size (default 256)
        num_layers  : number of stacked GRU layers (default 2)
        dropout     : dropout probability (default 0.2)

    Test checks:
        - forward(x, h) returns (logits, hidden) with correct shapes
        - logits shape: (batch, seq_len, vocab_size)
        - hidden shape: (num_layers, batch, hidden_dim)
        - init_hidden(batch_size) returns a zero tensor of the correct shape
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 64,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        # TODO: Define self.embedding, self.gru, self.fc
        raise NotImplementedError("Implement CharLevelRNN.__init__")

    def forward(
        self, x: torch.Tensor, hidden: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # TODO: Embed x, pass through GRU, project to vocab_size
        raise NotImplementedError("Implement CharLevelRNN.forward")

    def init_hidden(self, batch_size: int, device: str = "cpu") -> torch.Tensor:
        """Return a zero hidden state tensor of shape (num_layers, batch_size, hidden_dim)."""
        # TODO: Return zeros tensor on the correct device
        raise NotImplementedError("Implement CharLevelRNN.init_hidden")

    def generate(
        self,
        seed_chars: torch.Tensor,
        max_length: int = 200,
        temperature: float = 1.0,
        device: str = "cpu",
    ) -> List[int]:
        """
        Autoregressively generate a sequence of character indices.

        Steps:
            1. Encode seed_chars through the model to warm up hidden state
            2. At each step, sample the next character from the output distribution
               scaled by `temperature` (higher = more random, lower = more greedy)
            3. Feed the sampled character as the next input
            4. Stop after max_length steps

        Args:
            seed_chars : tensor of shape (1, seed_len) with seed character indices
            max_length : number of characters to generate
            temperature: sampling temperature

        Returns:
            list of generated character indices (not including the seed)

        Test checks:
            - Returns a list of integers with length == max_length
            - All values are valid vocab indices (0 <= idx < vocab_size)
        """
        # TODO: Implement autoregressive character generation
        raise NotImplementedError("Implement CharLevelRNN.generate")


class WordLevelLSTM(nn.Module):
    """
    Word-level LSTM for product description generation.

    Architecture:
        Embedding(vocab_size, embed_dim)
        LSTM(embed_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout)
        Dropout(dropout)
        Linear(hidden_dim, vocab_size)

    Args:
        vocab_size  : vocabulary size (number of unique tokens)
        embed_dim   : embedding dimension (default 128)
        hidden_dim  : LSTM hidden state size (default 512)
        num_layers  : number of stacked LSTM layers (default 2)
        dropout     : dropout probability (default 0.3)

    Test checks:
        - forward(x) returns logits of shape (batch, seq_len, vocab_size)
        - forward(x, hidden) correctly accepts and threads hidden state
        - init_hidden returns (h_0, c_0) tuple each of shape (num_layers, batch, hidden_dim)
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 512,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        # TODO: Define embedding, lstm, dropout, fc layers
        raise NotImplementedError("Implement WordLevelLSTM.__init__")

    def forward(
        self,
        x: torch.Tensor,
        hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # TODO: Embed -> LSTM -> Dropout -> Linear; return (logits, hidden)
        raise NotImplementedError("Implement WordLevelLSTM.forward")

    def init_hidden(
        self, batch_size: int, device: str = "cpu"
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (h_0, c_0) zero tensors of shape (num_layers, batch_size, hidden_dim)."""
        # TODO: Return tuple of two zero tensors
        raise NotImplementedError("Implement WordLevelLSTM.init_hidden")


class BidirectionalRNN(nn.Module):
    """
    Bidirectional LSTM encoder for context-aware text understanding.

    Architecture:
        Embedding(vocab_size, embed_dim)
        LSTM(embed_dim, hidden_dim, num_layers,
             batch_first=True, bidirectional=True, dropout=dropout)
        Linear(hidden_dim * 2, output_dim)  # *2 because bidirectional

    Args:
        vocab_size  : vocabulary size
        embed_dim   : embedding dimension (default 128)
        hidden_dim  : LSTM hidden size per direction (default 256)
        output_dim  : size of the final output vector (default 128)
        num_layers  : number of LSTM layers (default 2)
        dropout     : dropout probability (default 0.3)

    Test checks:
        - forward(x) returns tensor of shape (batch, seq_len, output_dim)
        - Confirms bidirectional processing (output dim = hidden_dim * 2 before projection)
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 256,
        output_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        # TODO: Define embedding, bidirectional LSTM, projection linear layer
        raise NotImplementedError("Implement BidirectionalRNN.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: Embed -> BiLSTM -> project; return (batch, seq_len, output_dim)
        raise NotImplementedError("Implement BidirectionalRNN.forward")
