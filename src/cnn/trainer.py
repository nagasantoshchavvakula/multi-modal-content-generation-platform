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
    # raise NotImplementedError("Implement train_autoencoder")
    
    # Move model to the specified device
    model = model.to(device)
    # Set up optimizer and criterion
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    # Reconstruction loss criterion
    criterion = nn.MSELoss()
    
    # List to store average loss for each epoch
    epoch_losses = []
    
    for epoch in range(num_epochs):
        model.train()  # Set model to training mode
        running_loss = 0.0
        
        for images, _ in train_loader:
            # Move images to the specified device
            images = images.to(device)
            # Zero the gradients
            optimizer.zero_grad()
            outputs = model(images)  # Forward pass
            loss = criterion(outputs, images)  # Compute reconstruction loss
            loss.backward()  # Backward pass
            optimizer.step()  # Update weights
            running_loss += loss.item()
        avg_loss = running_loss / len(train_loader)  # Average loss for the epoch
        epoch_losses.append(avg_loss)
        
    # Return the list of average losses per epoch
    return epoch_losses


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
    # raise NotImplementedError("Implement evaluate_reconstruction")
    # Move model to the specified device
    model = model.to(device)
    model.eval()  # Set model to evaluation mode
    
    criterion = nn.MSELoss(reduction='sum')  # Sum to compute total loss
    total_loss = 0.0 # Total loss accumulator
    total_samples = 0  # Total number of samples evaluated 
    
    with torch.no_grad():  # Disable gradient computation
        
        for images, _ in test_loader:
            images = images.to(device)
            
            outputs = model(images)  # Forward pass
            loss = criterion(outputs, images)  # Compute reconstruction loss
            batch_size = images.size(0) # Number of samples in the batch
            total_loss += loss.item() * batch_size  # Accumulate total loss(product of loss and batch size)
            total_samples += batch_size  # Accumulate total number of samples
            
    avg_loss = total_loss / total_samples  # Average loss over all samples
    
    # Return the evaluation results as a dictionary
    return {
        "mse_loss": avg_loss,
        "num_samples": total_samples
    }
