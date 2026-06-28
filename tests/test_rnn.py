"""
Test Suite — Module 2: RNN Text Generator
==========================================
Run: pytest tests/test_rnn.py -v

All tests use tiny synthetic vocabularies and short sequences.
No pre-trained model downloads required.

HOW TO PASS:
    Implement every class and method marked # TODO in:
        src/rnn/text_generator.py
        src/rnn/seq2seq.py
"""

import pytest
import torch
import torch.nn as nn

from src.rnn.text_generator import CharLevelRNN, WordLevelLSTM, BidirectionalRNN
from src.rnn.seq2seq import Encoder, BahdanauAttention, Decoder, Seq2SeqModel

# ---------------------------------------------------------------------------
# Shared config
# ---------------------------------------------------------------------------

VOCAB_SIZE = 50
BATCH = 4
SEQ_LEN = 20
EMBED_DIM = 32
HIDDEN_DIM = 64
NUM_LAYERS = 2


# ---------------------------------------------------------------------------
# CharLevelRNN tests
# ---------------------------------------------------------------------------

class TestCharLevelRNN:
    @pytest.fixture
    def model(self):
        return CharLevelRNN(
            vocab_size=VOCAB_SIZE,
            embed_dim=EMBED_DIM,
            hidden_dim=HIDDEN_DIM,
            num_layers=NUM_LAYERS,
        )

    @pytest.fixture
    def batch(self):
        return torch.randint(0, VOCAB_SIZE, (BATCH, SEQ_LEN))

    def test_forward_logits_shape(self, model, batch):
        """logits must be (batch, seq_len, vocab_size)."""
        logits, _ = model(batch)
        assert logits.shape == (BATCH, SEQ_LEN, VOCAB_SIZE), (
            f"Expected ({BATCH}, {SEQ_LEN}, {VOCAB_SIZE}), got {logits.shape}."
        )

    def test_forward_hidden_shape(self, model, batch):
        """hidden must be (num_layers, batch, hidden_dim)."""
        _, hidden = model(batch)
        assert hidden.shape == (NUM_LAYERS, BATCH, HIDDEN_DIM), (
            f"Expected ({NUM_LAYERS}, {BATCH}, {HIDDEN_DIM}), got {hidden.shape}."
        )

    def test_init_hidden_shape(self, model):
        """init_hidden must return zeros of (num_layers, batch, hidden_dim)."""
        h = model.init_hidden(BATCH)
        assert h.shape == (NUM_LAYERS, BATCH, HIDDEN_DIM), (
            f"Expected ({NUM_LAYERS}, {BATCH}, {HIDDEN_DIM}), got {h.shape}."
        )
        assert torch.all(h == 0), "init_hidden must return a zero tensor."

    def test_forward_with_provided_hidden(self, model, batch):
        """forward() must accept and use a provided hidden state."""
        h = model.init_hidden(BATCH)
        logits, h_new = model(batch, h)
        assert logits.shape == (BATCH, SEQ_LEN, VOCAB_SIZE)

    def test_generate_length(self, model):
        """generate() must return exactly max_length indices."""
        seed = torch.randint(0, VOCAB_SIZE, (1, 5))
        generated = model.generate(seed, max_length=30)
        assert len(generated) == 30, (
            f"Expected 30 generated characters, got {len(generated)}."
        )

    def test_generate_valid_indices(self, model):
        """All generated indices must be valid vocabulary indices."""
        seed = torch.randint(0, VOCAB_SIZE, (1, 3))
        generated = model.generate(seed, max_length=20)
        assert all(0 <= idx < VOCAB_SIZE for idx in generated), (
            "Generated indices contain values outside the valid vocabulary range."
        )


# ---------------------------------------------------------------------------
# WordLevelLSTM tests
# ---------------------------------------------------------------------------

class TestWordLevelLSTM:
    @pytest.fixture
    def model(self):
        return WordLevelLSTM(
            vocab_size=VOCAB_SIZE,
            embed_dim=EMBED_DIM,
            hidden_dim=HIDDEN_DIM,
            num_layers=NUM_LAYERS,
        )

    @pytest.fixture
    def batch(self):
        return torch.randint(0, VOCAB_SIZE, (BATCH, SEQ_LEN))

    def test_forward_logits_shape(self, model, batch):
        """logits must be (batch, seq_len, vocab_size)."""
        logits, _ = model(batch)
        assert logits.shape == (BATCH, SEQ_LEN, VOCAB_SIZE), (
            f"Expected ({BATCH}, {SEQ_LEN}, {VOCAB_SIZE}), got {logits.shape}."
        )

    def test_forward_hidden_is_tuple(self, model, batch):
        """LSTM hidden state must be a (h, c) tuple."""
        _, hidden = model(batch)
        assert isinstance(hidden, tuple) and len(hidden) == 2, (
            "WordLevelLSTM.forward must return hidden as (h_n, c_n) tuple."
        )

    def test_forward_hidden_shapes(self, model, batch):
        """h and c must each be (num_layers, batch, hidden_dim)."""
        _, (h, c) = model(batch)
        expected = (NUM_LAYERS, BATCH, HIDDEN_DIM)
        assert h.shape == expected, f"h_n shape mismatch: expected {expected}, got {h.shape}."
        assert c.shape == expected, f"c_n shape mismatch: expected {expected}, got {c.shape}."

    def test_init_hidden_returns_tuple(self, model):
        """init_hidden must return (h_0, c_0) tuple of zero tensors."""
        h, c = model.init_hidden(BATCH)
        expected = (NUM_LAYERS, BATCH, HIDDEN_DIM)
        assert h.shape == expected
        assert c.shape == expected
        assert torch.all(h == 0) and torch.all(c == 0), "init_hidden tensors must be zeros."

    def test_threaded_hidden_state(self, model, batch):
        """Passing hidden state between forward calls must work without error."""
        hidden = model.init_hidden(BATCH)
        logits1, hidden = model(batch, hidden)
        logits2, hidden = model(batch, hidden)
        assert logits2.shape == (BATCH, SEQ_LEN, VOCAB_SIZE)


# ---------------------------------------------------------------------------
# BidirectionalRNN tests
# ---------------------------------------------------------------------------

class TestBidirectionalRNN:
    OUTPUT_DIM = 32

    @pytest.fixture
    def model(self):
        return BidirectionalRNN(
            vocab_size=VOCAB_SIZE,
            embed_dim=EMBED_DIM,
            hidden_dim=HIDDEN_DIM,
            output_dim=self.OUTPUT_DIM,
            num_layers=NUM_LAYERS,
        )

    def test_output_shape(self, model):
        """Output must be (batch, seq_len, output_dim)."""
        x = torch.randint(0, VOCAB_SIZE, (BATCH, SEQ_LEN))
        out = model(x)
        assert out.shape == (BATCH, SEQ_LEN, self.OUTPUT_DIM), (
            f"Expected ({BATCH}, {SEQ_LEN}, {self.OUTPUT_DIM}), got {out.shape}. "
            "Remember to project from hidden_dim*2 to output_dim."
        )


# ---------------------------------------------------------------------------
# Seq2Seq model tests
# ---------------------------------------------------------------------------

SRC_VOCAB = 60
TGT_VOCAB = 55
SRC_LEN = 15
TGT_LEN = 10


@pytest.fixture
def encoder():
    return Encoder(
        vocab_size=SRC_VOCAB,
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
    )


@pytest.fixture
def decoder():
    return Decoder(
        vocab_size=TGT_VOCAB,
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
    )


class TestEncoder:
    def test_forward_outputs_shape(self, encoder):
        """Encoder outputs must be (batch, src_len, hidden_dim)."""
        src = torch.randint(0, SRC_VOCAB, (BATCH, SRC_LEN))
        outputs, (h, c) = encoder(src)
        assert outputs.shape == (BATCH, SRC_LEN, HIDDEN_DIM), (
            f"Expected ({BATCH}, {SRC_LEN}, {HIDDEN_DIM}), got {outputs.shape}."
        )

    def test_forward_hidden_shape(self, encoder):
        """Encoder hidden state shapes must be (num_layers, batch, hidden_dim)."""
        src = torch.randint(0, SRC_VOCAB, (BATCH, SRC_LEN))
        _, (h, c) = encoder(src)
        expected = (NUM_LAYERS, BATCH, HIDDEN_DIM)
        assert h.shape == expected and c.shape == expected


class TestBahdanauAttention:
    def test_context_shape(self):
        """context vector must be (batch, hidden_dim)."""
        attn = BahdanauAttention(hidden_dim=HIDDEN_DIM)
        dec_h = torch.rand(BATCH, HIDDEN_DIM)
        enc_out = torch.rand(BATCH, SRC_LEN, HIDDEN_DIM)
        context, weights = attn(dec_h, enc_out)
        assert context.shape == (BATCH, HIDDEN_DIM), (
            f"Expected context shape ({BATCH}, {HIDDEN_DIM}), got {context.shape}."
        )

    def test_attention_weights_shape(self):
        """Attention weights must be (batch, src_len)."""
        attn = BahdanauAttention(hidden_dim=HIDDEN_DIM)
        dec_h = torch.rand(BATCH, HIDDEN_DIM)
        enc_out = torch.rand(BATCH, SRC_LEN, HIDDEN_DIM)
        _, weights = attn(dec_h, enc_out)
        assert weights.shape == (BATCH, SRC_LEN), (
            f"Expected attention weights shape ({BATCH}, {SRC_LEN}), got {weights.shape}."
        )

    def test_attention_weights_sum_to_one(self):
        """Attention weights must sum to ~1.0 (they are a probability distribution)."""
        attn = BahdanauAttention(hidden_dim=HIDDEN_DIM)
        dec_h = torch.rand(BATCH, HIDDEN_DIM)
        enc_out = torch.rand(BATCH, SRC_LEN, HIDDEN_DIM)
        _, weights = attn(dec_h, enc_out)
        sums = weights.sum(dim=-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5), (
            f"Attention weights must sum to 1.0 per sample. Got sums: {sums}."
        )


class TestSeq2SeqModel:
    def test_forward_output_shape(self, encoder, decoder):
        """Seq2Seq output must be (batch, tgt_len-1, tgt_vocab_size)."""
        model = Seq2SeqModel(encoder, decoder)
        src = torch.randint(0, SRC_VOCAB, (BATCH, SRC_LEN))
        tgt = torch.randint(0, TGT_VOCAB, (BATCH, TGT_LEN))
        out = model(src, tgt)
        assert out.shape == (BATCH, TGT_LEN - 1, TGT_VOCAB), (
            f"Expected ({BATCH}, {TGT_LEN - 1}, {TGT_VOCAB}), got {out.shape}. "
            "The output should predict every token except the first (<sos>)."
        )

    def test_teacher_forcing_zero(self, encoder, decoder):
        """Model must work with teacher_forcing_ratio=0.0 (fully autoregressive)."""
        model = Seq2SeqModel(encoder, decoder, teacher_forcing_ratio=0.0)
        src = torch.randint(0, SRC_VOCAB, (BATCH, SRC_LEN))
        tgt = torch.randint(0, TGT_VOCAB, (BATCH, TGT_LEN))
        out = model(src, tgt)
        assert out.shape == (BATCH, TGT_LEN - 1, TGT_VOCAB)

    def test_teacher_forcing_one(self, encoder, decoder):
        """Model must work with teacher_forcing_ratio=1.0 (fully teacher-forced)."""
        model = Seq2SeqModel(encoder, decoder, teacher_forcing_ratio=1.0)
        src = torch.randint(0, SRC_VOCAB, (BATCH, SRC_LEN))
        tgt = torch.randint(0, TGT_VOCAB, (BATCH, TGT_LEN))
        out = model(src, tgt)
        assert out.shape == (BATCH, TGT_LEN - 1, TGT_VOCAB)
