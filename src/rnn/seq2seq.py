"""
Module 2: Sequence-to-Sequence Model for Text Summarization
=============================================================
Implement an encoder-decoder Seq2Seq model with attention.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class Encoder(nn.Module):
    """
    LSTM Encoder for the Seq2Seq model.

    Architecture:
        Embedding(vocab_size, embed_dim)
        LSTM(embed_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout)

    Args:
        vocab_size : source vocabulary size
        embed_dim  : embedding dimension
        hidden_dim : LSTM hidden size
        num_layers : number of LSTM layers
        dropout    : dropout probability

    Test checks:
        - forward(src) returns (outputs, (hidden, cell))
        - outputs shape: (batch, src_len, hidden_dim)
        - hidden / cell shape: (num_layers, batch, hidden_dim)
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        # TODO: Define embedding and LSTM
        # raise NotImplementedError("Implement Encoder.__init__")
        
        # Convert token IDs to dense vectors
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim,
        )
        # Encode the input sequence into hidden states
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,  # No dropout for single layer
        )

    def forward(
        self, src: torch.Tensor
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # TODO: Embed src, pass through LSTM, return outputs and hidden states
        # raise NotImplementedError("Implement Encoder.forward")
        
        # Convert token IDs into embeddings
        embedded = self.embedding(src)  # Shape: (batch, src_len, embed_dim)
        
        # Pass embeddings through the LSTM
        outputs, (hidden, cell) = self.lstm(embedded)  # outputs: (batch, src_len, hidden_dim)
        
        # Return the outputs and the final hidden and cell states
        return outputs, (hidden, cell)
        
class BahdanauAttention(nn.Module):
    """
    Bahdanau (additive) attention mechanism.

    Computes attention weights over encoder outputs conditioned on
    the decoder's current hidden state.

    Formula:
        score(h_dec, h_enc) = v^T * tanh(W1 * h_dec + W2 * h_enc)
        alpha = softmax(scores)
        context = sum(alpha * encoder_outputs)

    Args:
        hidden_dim : encoder and decoder hidden size

    Test checks:
        - forward(decoder_hidden, encoder_outputs) returns
          (context, attention_weights)
        - context shape: (batch, hidden_dim)
        - attention_weights shape: (batch, src_len) that sum to ~1.0
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        # TODO: Define W1, W2, v as Linear layers (no bias on v)
        # raise NotImplementedError("Implement BahdanauAttention.__init__")
        
        # Linear transformation for decode and encode states
        self.W1 = nn.Linear(hidden_dim, hidden_dim)
        self.W2 = nn.Linear(hidden_dim, hidden_dim)
        
        # Projects attention scores to a single value (no bias)
        self.v = nn.Linear(hidden_dim, 1, bias=False)   

    def forward(
        self,
        decoder_hidden: torch.Tensor,
        encoder_outputs: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # TODO: Compute attention scores, weights, and weighted context vector
        # raise NotImplementedError("Implement BahdanauAttention.forward")
        
        # Expand decoder hideen states across all source positions
        decoder_hidden = decoder_hidden.unsqueeze(1)  # Shape: (batch, 1, hidden_dim)
        
        # Compute attention scores
        scores = self.v(
            torch.tanh(
                self.W1(decoder_hidden) + 
                self.W2(encoder_outputs)
                )
            ).squeeze(-1)  # Shape: (batch, src_len) 
        
        # Normalize scores to get attention weights
        attention_weights = F.softmax(scores, dim=1)  # Shape: (batch, src_len)
        
        # Compute weighted context vector
        context = torch.bmm(
            attention_weights.unsqueeze(1), 
            encoder_outputs
        ).squeeze(1)  # Shape: (batch, hidden_dim)
        
        # Return context vector and attention weights
        return context, attention_weights
class Decoder(nn.Module):
    """
    LSTM Decoder with Bahdanau attention.

    At each step:
        1. Embed the previous token
        2. Concatenate embedding with context vector
        3. Pass through LSTM
        4. Project to vocabulary: Linear(hidden_dim, vocab_size)

    Args:
        vocab_size : target vocabulary size
        embed_dim  : embedding dimension
        hidden_dim : LSTM hidden size (must match encoder)
        num_layers : number of LSTM layers
        dropout    : dropout probability

    Test checks:
        - forward(tgt_token, hidden, cell, encoder_outputs) returns
          (logits, hidden, cell, attention_weights)
        - logits shape: (batch, vocab_size)
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        # TODO: Define embedding, attention (BahdanauAttention), LSTM, fc, dropout
        # raise NotImplementedError("Implement Decoder.__init__")
        
        # Convert token IDs to embeddings
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        
        # Attention module
        self.attention = BahdanauAttention(hidden_dim)
        
        # Dropout for embeddings
        self.dropout = nn.Dropout(dropout)
        
        # LSTM takes embeddings + context vector
        self.lstm = nn.LSTM(
            input_size=embed_dim + hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,  # No dropout for single layer
        )
        
        # Project hidden state to vocabulory
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(
        self,
        tgt_token: torch.Tensor,
        hidden: torch.Tensor,
        cell: torch.Tensor,
        encoder_outputs: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # TODO: Implement one decoding step with attention
        # raise NotImplementedError("Implement Decoder.forward")
        
        # Embed previous token
        embedded = self.embedding(tgt_token)
        embedded = self.dropout(embedded)  # Shape: (batch, embed_dim)
        embedded = embedded.unsqueeze(1)  # Shape: (batch, 1, embed_dim)
        
        # USe the top decode layer for attention
        context, attention_weights = self.attention(
            hidden[-1], 
            encoder_outputs
        )  # Shape: (batch, hidden_dim)
        
        # Add time dimension
        context = context.unsqueeze(1)  # Shape: (batch, 1, hidden_dim)
        
        # Combine embedding and context
        lstm_input = torch.cat((embedded, context), dim=2)  # Shape: (batch, 1, embed_dim + hidden_dim)
        
        # Decode one time step
        outputs, (hidden, cell) = self.lstm(
            lstm_input, 
            (hidden, cell)
        )  # outputs: (batch, 1, hidden_dim)
        
        # Convert hidden state to vocabulary logits
        logits = self.fc(outputs.squeeze(1))  # Shape: (batch, vocab_size
        
        # Return logits, updated hidden and cell states, and attention weights
        return logits, hidden, cell, attention_weights
class Seq2SeqModel(nn.Module):
    """
    Full Sequence-to-Sequence model for text summarization.

    Combines Encoder + Decoder with teacher forcing during training.

    Args:
        encoder         : Encoder instance
        decoder         : Decoder instance
        teacher_forcing_ratio : probability of using ground-truth token (default 0.5)

    Test checks:
        - forward(src, tgt) returns output tensor of shape
          (batch, tgt_len - 1, tgt_vocab_size)
        - Works with teacher_forcing_ratio = 0.0 (fully autoregressive)
        - Works with teacher_forcing_ratio = 1.0 (fully teacher-forced)
    """

    def __init__(
        self,
        encoder: Encoder,
        decoder: Decoder,
        teacher_forcing_ratio: float = 0.5,
    ):
        super().__init__()
        # TODO: Store encoder, decoder, teacher_forcing_ratio
        # raise NotImplementedError("Implement Seq2SeqModel.__init__")
        
        # Store model components and teacher forcing ratio
        self.encoder = encoder
        self.decoder = decoder
        self.teacher_forcing_ratio = teacher_forcing_ratio

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            src : (batch, src_len) source token indices
            tgt : (batch, tgt_len) target token indices (including <sos> token)

        Returns:
            outputs : (batch, tgt_len - 1, vocab_size) logits for each target step
        """
        # TODO: Encode src, then decode step-by-step using teacher forcing
        # raise NotImplementedError("Implement Seq2SeqModel.forward")
        
        # Get batch size and target length
        batch_size = src.size(0)
        tgt_len = tgt.size(1)
        vocab_size = self.decoder.fc.out_features
        
        # Store decoder predictions
        outputs = torch.zeros(
            batch_size, 
            tgt_len - 1, 
            vocab_size,
            device=src.device,
        )
        
        # Encode source sequence
        encoder_outputs, (hidden, cell) = self.encoder(src)
        
        # First decoder input is the <sos> token (tgt[:, 0])
        decoder_input = tgt[:, 0]  # Shape: (batch,)
        
        # Decode one token at a time
        for t in range(1, tgt_len):
            # Decode one step
            logits, hidden, cell, _ = self.decoder(
                decoder_input, 
                hidden, 
                cell, 
                encoder_outputs
            )
            
            # Save current prediction
            outputs[:, t - 1, :] = logits
            
            # Best predicted token
            predicted_token = logits.argmax(dim=1)  # Shape: (batch,)
            
            # Apply teacher forcing
            if torch.rand(1).item() < self.teacher_forcing_ratio:
                # Use ground-truth token as next input
                decoder_input = tgt[:, t]
            else:
                # Use model's own prediction as next input
                decoder_input = predicted_token
                
        # Return all decoder outputs
        return outputs
            

