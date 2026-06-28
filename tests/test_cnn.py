"""
Test Suite — Module 1: CNN Image Generator
==========================================
Run: pytest tests/test_cnn.py -v

All tests use small synthetic data so they run quickly on CPU.
You do NOT need a GPU or the Fashion-MNIST dataset to pass these tests.

HOW TO PASS:
    Implement every class and method marked with # TODO in:
        src/cnn/autoencoder.py
        src/cnn/trainer.py

    All 14 tests below must be green.
"""

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.cnn.autoencoder import ResidualBlock, ConvEncoder, ConvDecoder, Autoencoder
from src.cnn.trainer import train_autoencoder, evaluate_reconstruction

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

BATCH = 4
C, H, W = 1, 28, 28
LATENT_DIM = 64


@pytest.fixture
def sample_batch():
    """4 random grayscale 28x28 images in [0, 1]."""
    return torch.rand(BATCH, C, H, W)


@pytest.fixture
def autoencoder():
    return Autoencoder(in_channels=C, latent_dim=LATENT_DIM, image_size=H)


@pytest.fixture
def tiny_loader():
    """A DataLoader with 16 synthetic images for quick training tests."""
    images = torch.rand(16, C, H, W)
    labels = torch.zeros(16, dtype=torch.long)
    ds = TensorDataset(images, labels)
    return DataLoader(ds, batch_size=4)


# ---------------------------------------------------------------------------
# ResidualBlock tests
# ---------------------------------------------------------------------------

class TestResidualBlock:
    def test_same_channels_output_shape(self):
        """Output shape must equal input shape when channels are the same."""
        block = ResidualBlock(32, 32)
        x = torch.rand(2, 32, 14, 14)
        out = block(x)
        assert out.shape == x.shape, (
            f"Expected {x.shape}, got {out.shape}. "
            "The skip connection must preserve spatial dimensions."
        )

    def test_different_channels_output_shape(self):
        """Output channels must match out_channels when channels differ."""
        block = ResidualBlock(32, 64)
        x = torch.rand(2, 32, 14, 14)
        out = block(x)
        assert out.shape == (2, 64, 14, 14), (
            f"Expected (2, 64, 14, 14), got {out.shape}. "
            "Use a 1x1 conv shortcut to project when channels change."
        )

    def test_gradients_flow(self):
        """Loss.backward() must not raise and gradients must be non-None."""
        block = ResidualBlock(16, 16)
        x = torch.rand(2, 16, 8, 8, requires_grad=True)
        loss = block(x).sum()
        loss.backward()
        assert x.grad is not None, "Gradients did not flow back through ResidualBlock."


# ---------------------------------------------------------------------------
# ConvEncoder tests
# ---------------------------------------------------------------------------

class TestConvEncoder:
    def test_output_shape_grayscale(self, sample_batch):
        """Encoder must return (batch, latent_dim) for grayscale input."""
        enc = ConvEncoder(in_channels=1, latent_dim=LATENT_DIM, image_size=28)
        out = enc(sample_batch)
        assert out.shape == (BATCH, LATENT_DIM), (
            f"Expected ({BATCH}, {LATENT_DIM}), got {out.shape}."
        )

    def test_output_shape_rgb(self):
        """Encoder must handle 3-channel RGB input."""
        enc = ConvEncoder(in_channels=3, latent_dim=64, image_size=32)
        x = torch.rand(2, 3, 32, 32)
        out = enc(x)
        assert out.shape == (2, 64), f"Expected (2, 64), got {out.shape}."

    def test_output_is_differentiable(self, sample_batch):
        """Encoder output must be differentiable."""
        enc = ConvEncoder(in_channels=1, latent_dim=LATENT_DIM, image_size=28)
        out = enc(sample_batch)
        out.sum().backward()  # must not raise


# ---------------------------------------------------------------------------
# ConvDecoder tests
# ---------------------------------------------------------------------------

class TestConvDecoder:
    def test_output_shape(self):
        """Decoder must return (batch, channels, H, W)."""
        dec = ConvDecoder(out_channels=C, latent_dim=LATENT_DIM, image_size=H)
        z = torch.rand(BATCH, LATENT_DIM)
        out = dec(z)
        assert out.shape == (BATCH, C, H, W), (
            f"Expected ({BATCH}, {C}, {H}, {W}), got {out.shape}. "
            "Check your transposed conv layers and projection."
        )

    def test_output_values_bounded(self):
        """Pixel values must be in a bounded range (use Tanh or Sigmoid)."""
        dec = ConvDecoder(out_channels=C, latent_dim=LATENT_DIM, image_size=H)
        z = torch.rand(BATCH, LATENT_DIM)
        out = dec(z)
        assert out.min() >= -1.01 and out.max() <= 1.01, (
            f"Pixel values out of range [-1, 1]: min={out.min():.3f}, max={out.max():.3f}. "
            "Apply Tanh (or Sigmoid for [0,1]) as the final activation."
        )


# ---------------------------------------------------------------------------
# Autoencoder integration tests
# ---------------------------------------------------------------------------

class TestAutoencoder:
    def test_encode_shape(self, autoencoder, sample_batch):
        """encode() must return a tensor of shape (batch, latent_dim)."""
        z = autoencoder.encode(sample_batch)
        assert z.shape == (BATCH, LATENT_DIM), (
            f"encode() returned {z.shape}, expected ({BATCH}, {LATENT_DIM})."
        )

    def test_decode_shape(self, autoencoder):
        """decode() must return a tensor of shape (batch, C, H, W)."""
        z = torch.rand(BATCH, LATENT_DIM)
        out = autoencoder.decode(z)
        assert out.shape == (BATCH, C, H, W), (
            f"decode() returned {out.shape}, expected ({BATCH}, {C}, {H}, {W})."
        )

    def test_forward_shape_preserved(self, autoencoder, sample_batch):
        """forward() output shape must equal input shape."""
        out = autoencoder(sample_batch)
        assert out.shape == sample_batch.shape, (
            f"forward() returned {out.shape}, expected {sample_batch.shape}. "
            "The reconstruction must have the same shape as the input."
        )

    def test_reconstruction_loss_finite(self, autoencoder, sample_batch):
        """MSE reconstruction loss must be a finite number."""
        recon = autoencoder(sample_batch)
        loss = nn.MSELoss()(recon, sample_batch)
        assert loss.item() == loss.item(), "Loss is NaN."
        assert loss.item() < float("inf"), "Loss is infinite."

    def test_generate_variation_shape(self, autoencoder, sample_batch):
        """generate_variation() output shape must match input shape."""
        variation = autoencoder.generate_variation(sample_batch, noise_scale=0.1)
        assert variation.shape == sample_batch.shape, (
            f"generate_variation() returned {variation.shape}, expected {sample_batch.shape}."
        )

    def test_generate_variation_differs_from_input(self, autoencoder, sample_batch):
        """Variation must not be identical to the input (noise was applied)."""
        variation = autoencoder.generate_variation(sample_batch, noise_scale=0.5)
        assert not torch.allclose(variation, sample_batch), (
            "generate_variation() returned the same tensor as the input. "
            "Make sure you add noise to the latent vector."
        )


# ---------------------------------------------------------------------------
# Training loop tests
# ---------------------------------------------------------------------------

class TestTrainingLoop:
    def test_returns_correct_number_of_losses(self, autoencoder, tiny_loader):
        """train_autoencoder must return one loss value per epoch."""
        num_epochs = 3
        losses = train_autoencoder(autoencoder, tiny_loader, num_epochs=num_epochs)
        assert len(losses) == num_epochs, (
            f"Expected list of length {num_epochs}, got {len(losses)}."
        )

    def test_loss_decreases(self, tiny_loader):
        """Loss at the last epoch must be lower than at the first epoch."""
        model = Autoencoder(in_channels=C, latent_dim=32, image_size=H)
        losses = train_autoencoder(model, tiny_loader, num_epochs=5, learning_rate=1e-3)
        assert losses[-1] < losses[0], (
            f"Loss did not decrease: first={losses[0]:.4f}, last={losses[-1]:.4f}. "
            "Check your optimizer step and loss computation."
        )

    def test_evaluate_reconstruction_keys(self, autoencoder, tiny_loader):
        """evaluate_reconstruction must return a dict with required keys."""
        result = evaluate_reconstruction(autoencoder, tiny_loader)
        assert "mse_loss" in result, "Missing key 'mse_loss' in evaluation result."
        assert "num_samples" in result, "Missing key 'num_samples' in evaluation result."

    def test_evaluate_num_samples(self, autoencoder, tiny_loader):
        """num_samples must equal the total number of samples in the loader."""
        result = evaluate_reconstruction(autoencoder, tiny_loader)
        expected = sum(len(b[0]) for b in tiny_loader)
        assert result["num_samples"] == expected, (
            f"Expected num_samples={expected}, got {result['num_samples']}."
        )
