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
        # raise NotImplementedError("Implement CharLevelRNN.__init__")
        
        # Embedding layer to convert character indices to dense vectors
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size, 
            embedding_dim=embed_dim
        )
        
        # Multi layer GRU for sequence modeling
        self.gru = nn.GRU(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        
        # Fully connected layer to map hidden states to vocabulary logits
        self.fc = nn.Linear(
            in_features=hidden_dim, 
            out_features=vocab_size
        )

    def forward(
        self, x: torch.Tensor, hidden: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # TODO: Embed x, pass through GRU, project to vocab_size
        # raise NotImplementedError("Implement CharLevelRNN.forward")
        
        # Convert character indices into embeddings
        embedded = self.embedding(x)  # Shape: (batch, seq_len, embed_dim)
        
        # Pass embeddings through the GRU
        output, hidden = self.gru(embedded, hidden)  # output: (batch, seq_len, hidden_dim)
        
        # Project GRU outputs to vocabulary logits
        logits = self.fc(output)  # Shape: (batch, seq_len, vocab_size
        
        # Return logits and updated hidden state
        return logits, hidden

    def init_hidden(self, batch_size: int, device: str = "cpu") -> torch.Tensor:
        """Return a zero hidden state tensor of shape (num_layers, batch_size, hidden_dim)."""
        # TODO: Return zeros tensor on the correct device
        # raise NotImplementedError("Implement CharLevelRNN.init_hidden")
        
        # Return a tensor of zeros for the initial hidden state
        return torch.zeros(
            self.num_layers, 
            batch_size, 
            self.hidden_dim, 
            device=device
        )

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
        # raise NotImplementedError("Implement CharLevelRNN.generate")
        
        # Set the model to evaluation mode
        self.eval()

        # Store generated character indices
        generated_chars = []

        # Disable gradient computation during inference
        with torch.no_grad():

            # Initialize the hidden state
            hidden = self.init_hidden(
                batch_size=1,
                device=device,
            )

            # Move the seed sequence to the specified device
            seed_chars = seed_chars.to(device)

            # ----------------------------------------------------------
            # Warm up the GRU by passing the entire seed sequence.
            # This updates the hidden state before generation starts.
            # ----------------------------------------------------------
            _, hidden = self.forward(seed_chars, hidden)

            # Start generation from the last character of the seed
            current_input = seed_chars[:, -1:]

            # ----------------------------------------------------------
            # Generate one character at a time.
            # ----------------------------------------------------------
            for _ in range(max_length):

                # Forward pass using the previous character
                logits, hidden = self.forward(current_input, hidden)

                # Get logits corresponding to the last time step
                logits = logits[:, -1, :]

                # Apply temperature scaling
                logits = logits / temperature

                # Convert logits to probabilities
                probabilities = torch.softmax(logits, dim=-1)

                # Sample the next character from the probability distribution
                next_char = torch.multinomial(
                    probabilities,
                    num_samples=1,
                )

                # Save generated character index
                generated_chars.append(next_char.item())

                # Feed the predicted character back into the model
                current_input = next_char

        # Return the generated character indices
        return generated_chars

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
        # raise NotImplementedError("Implement WordLevelLSTM.__init__")
        
        # Embedding layer to covert word indices into dense vectors
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim
        )
        
        # Multi layer LSTM for sequence modeling
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        
        # Dropout layer to prevent overfitting
        self.dropout = nn.Dropout(p=dropout)
        
        # Fully connected layer to project LSTM outputs to vocabulary logits
        self.fc = nn.Linear(
            in_features=hidden_dim,
            out_features=vocab_size
        )

    def forward(
        self,
        x: torch.Tensor,
        hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # TODO: Embed -> LSTM -> Dropout -> Linear; return (logits, hidden)
        # raise NotImplementedError("Implement WordLevelLSTM.forward")
        
        # Convert word indices into dense embedding vectors
        embedded = self.embedding(x)  # Shape: (batch, seq_len, embed_dim
        
        # Pass embeddings through the LSTM
        output, hidden = self.lstm(embedded, hidden)  # output: (batch, seq_len, hidden_dim)
        
        # Apply dropouts to LSTM outputs
        output = self.dropout(output)
        
        # Projects hidden states representations to vocabulary logits
        logits = self.fc(output)  # Shape: (batch, seq_len, vocab_size)
        
        # Return logits and updated hidden state
        return logits, hidden

    def init_hidden(
        self, batch_size: int, device: str = "cpu"
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (h_0, c_0) zero tensors of shape (num_layers, batch_size, hidden_dim)."""
        # TODO: Return tuple of two zero tensors
        # raise NotImplementedError("Implement WordLevelLSTM.init_hidden")
        h_0 = torch.zeros(
            self.num_layers, 
            batch_size, 
            self.hidden_dim, 
            device=device
        )
        # Initialize cell state (c_0) with zeros
        c_0 = torch.zeros(
            self.num_layers, 
            batch_size, 
            self.hidden_dim, 
            device=device
        )
        
        # Return the initial hidden and cell states as a tuple
        return (h_0, c_0)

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
        # raise NotImplementedError("Implement BidirectionalRNN.__init__")
        
        # Embedding layer to convert token indices into dense vectors
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim
        )
        
        # Bidrectional LSTM
        # Since it is bidirectional, the output feature size becomes
        # hidden_dim * 2 (forward + backward hidden states)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        
        # Linear layer to project the concatenated forward and backward
        # hidden states to the desired output dimension
        self.fc = nn.Linear(
            in_features=hidden_dim * 2,
            out_features=output_dim,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: Embed -> BiLSTM -> project; return (batch, seq_len, output_dim)
        # raise NotImplementedError("Implement BidirectionalRNN.forward")
        
        # Convert token indices into dense embedding vectors
        embedded = self.embedding(x)

        # Pass embeddings through the bidirectional LSTM
        outputs, _ = self.lstm(embedded)

        # Project the bidirectional outputs to the desired output dimension
        outputs = self.fc(outputs)

        # Return projected outputs
        return outputs
