"""
Module 1: CNN Training Loop
============================
Implement the training and evaluation functions below.
The tests will call these functions with small synthetic data.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import List, Dict
from src.cnn.autoencoder import Autoencoder


def train_autoencoder(
    model: Autoencoder,
    train_loader: DataLoader,
    num_epochs: int,
    learning_rate: float = 1e-3,
    device: str = "cpu",
) -> List[float]:
    """
    Train the autoencoder using MSE reconstruction loss.

    Requirements:
        - Use Adam optimizer with the given learning_rate
        - Use nn.MSELoss() as the reconstruction criterion
        - Move model and batches to `device`
        - Return a list of average training losses, one value per epoch

    Args:
        model        : Autoencoder instance
        train_loader : DataLoader yielding (images, labels) batches
        num_epochs   : number of training epochs
        learning_rate: Adam learning rate
        device       : "cpu" or "cuda"

    Returns:
        epoch_losses : list of length num_epochs with average loss per epoch

    Test checks:
        - Returns a list of length num_epochs
        - Loss at final epoch < loss at first epoch (loss decreases)
        - All loss values are finite (no NaN / Inf)
    """
    # TODO: Set up optimizer and criterion
    # TODO: Write the training loop
    # TODO: Collect and return epoch losses
    raise NotImplementedError("Implement train_autoencoder")


def evaluate_reconstruction(
    model: Autoencoder,
    test_loader: DataLoader,
    device: str = "cpu",
) -> Dict[str, float]:
    """
    Evaluate reconstruction quality on a test set.

    Returns a dict with:
        {
            "mse_loss"  : average MSE between input and reconstruction,
            "num_samples": total number of samples evaluated
        }

    Test checks:
        - Returns a dict with keys "mse_loss" and "num_samples"
        - mse_loss is a positive finite float
        - num_samples matches the test set size
    """
    # TODO: Implement evaluation without gradient computation
    raise NotImplementedError("Implement evaluate_reconstruction")
