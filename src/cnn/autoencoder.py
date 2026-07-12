"""
Module 1: CNN-Based Image Generator
====================================
Implement the classes below. Each class has a docstring explaining what it
must do and what the test suite will check.

Search for "# TODO" to find every place you need to write code.
Do NOT change any method signatures — the tests depend on them.
"""

import torch
import torch.nn as nn
from typing import Tuple


class ResidualBlock(nn.Module):
    """
    A residual (skip-connection) block used inside the encoder and decoder.

    Architecture:
        x --> Conv2d --> BN --> ReLU --> Conv2d --> BN --> (+x) --> ReLU --> out

    The skip connection adds the INPUT directly to the output of the two
    conv layers (identity shortcut). If the number of channels changes you
    must use a 1x1 conv to project x before adding.

    Args:
        in_channels  : number of input feature-map channels
        out_channels : number of output feature-map channels

    Test checks:
        - Output shape == input shape when in_channels == out_channels
        - Output shape channels == out_channels when they differ
        - Gradients flow back through the skip connection (no dead neurons)
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        # TODO: Define self.conv1, self.bn1, self.conv2, self.bn2
        # TODO: Define self.shortcut (identity or 1x1 conv if channels differ)
        # TODO: Define self.relu
        # raise NotImplementedError("Implement ResidualBlock.__init__")
        
        # Define the first convolutional layer
        self.conv1 = nn.Conv2d(
            in_channels, 
            out_channels, 
            kernel_size=3, 
            stride=1, 
            padding=1
        )
        # Define the first batch normalization layer
        self.bn1 = nn.BatchNorm2d(out_channels)
        # Define the second convolutional layer
        self.conv2 = nn.Conv2d(
            out_channels, 
            out_channels, 
            kernel_size=3, 
            stride=1, 
            padding=1
        )
        # Define the second batch normalization layer
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # Define the shortcut connection
        if in_channels == out_channels:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm2d(out_channels)
            )
            
        # Define the ReLU activation function
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: Implement the forward pass with skip connection
        # raise NotImplementedError("Implement ResidualBlock.forward")
        
        # Compute the identity shortcut
        identity = self.shortcut(x)
        
        # Pass through the first convolutional layer, batch normalization, and ReLU
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        # Pass through the second convolutional layer and batch normalization
        out = self.conv2(out)
        out = self.bn2(out)
        
        # Add the identity shortcut to the output
        out+= identity
        out = self.relu(out)
        
        # Return the final output
        return out
        
class ConvEncoder(nn.Module):
    """
    CNN Encoder: compresses an image into a latent vector.

    Architecture (minimum requirements):
        Conv2d(in_channels, 32, 3, stride=2, padding=1) -> BN -> ReLU
        Conv2d(32, 64, 3, stride=2, padding=1)          -> BN -> ReLU
        Conv2d(64, 128, 3, stride=2, padding=1)         -> BN -> ReLU
        ResidualBlock(128, 128)
        Flatten -> Linear -> latent_dim

    Args:
        in_channels : image channels (1 for grayscale, 3 for RGB)
        latent_dim  : size of the compressed latent vector
        image_size  : spatial size of the input image (assumed square)

    Test checks:
        - Output shape is (batch_size, latent_dim)
        - Works for both grayscale (1 ch) and RGB (3 ch) inputs
    """

    def __init__(self, in_channels: int = 1, latent_dim: int = 128, image_size: int = 28):
        super().__init__()
        self.latent_dim = latent_dim
        # TODO: Build the convolutional layers described above
        # TODO: Calculate the flattened size after the conv layers
        # TODO: Add a Linear layer projecting to latent_dim
        # raise NotImplementedError("Implement ConvEncoder.__init__")
        
        # Define the convolutional layers
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            # Add a ResidualBlock
            ResidualBlock(128, 128)
        )
        # Calculate the size of the feature map after the conv layers
        # Assuming input image size is square and divisible by 8 (due to 3 stride=2 conv layers)
        feature_map_size = image_size 
        for _ in range(3):  # 3 conv layers with stride=2
            feature_map_size = (feature_map_size + 1) // 2  # ceil division for odd sizes
        
        # Calculate the flattened size after the conv layers
        feature_size = 128 * feature_map_size * feature_map_size
        self.flattened_size = feature_size 
        
        # Define the flattening and linear projection layers
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(feature_size, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: Pass x through conv layers, flatten, project to latent vector
        # raise NotImplementedError("Implement ConvEncoder.forward")
        
        # Pass through the convolutional feature extractor
        x = self.features(x)
        x = self.flatten(x)
        # Project to latent vector
        x = self.fc(x)
        
        # Return the latent vector
        return x
    
class ConvDecoder(nn.Module):
    """
    CNN Decoder: reconstructs an image from a latent vector.

    Architecture (minimum requirements):
        Linear(latent_dim, 128 * h * w) -> Reshape
        ConvTranspose2d(128, 64, 4, stride=2, padding=1)  -> BN -> ReLU
        ConvTranspose2d(64, 32, 4, stride=2, padding=1)   -> BN -> ReLU
        ConvTranspose2d(32, out_channels, 4, stride=2, padding=1) -> Tanh/Sigmoid

    Args:
        out_channels : image channels (1 for grayscale, 3 for RGB)
        latent_dim   : size of the input latent vector
        image_size   : spatial size of the target output image (assumed square)

    Test checks:
        - Output shape is (batch_size, out_channels, image_size, image_size)
        - Output pixel values are in a bounded range (e.g., [-1, 1] or [0, 1])
    """

    def __init__(self, out_channels: int = 1, latent_dim: int = 128, image_size: int = 28):
        super().__init__()
        self.image_size = image_size
        # TODO: Build the transposed conv layers described above
        # TODO: Calculate the starting spatial size before upsampling
        # raise NotImplementedError("Implement ConvDecoder.__init__")
        feature_map_size = image_size
        for _ in range(3):  # 3 conv transpose layers with stride=2
            feature_map_size = (feature_map_size + 1) // 2  # ceil division for odd sizes
            
        self.feature_map_size = feature_map_size
        
        self.fc = nn.Linear(
            latent_dim, 
            128 * feature_map_size * feature_map_size
        )
        
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            nn.ConvTranspose2d(32, out_channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh()  # Assuming output is normalized to [-1, 1]
        )
        

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # TODO: Project z, reshape, pass through transposed conv layers
        # raise NotImplementedError("Implement ConvDecoder.forward")
        # Project the latent vector to the feature map size
        x = self.fc(z)
        
        x = x.view(
            z.size(0), 128, self.feature_map_size, self.feature_map_size
        )
        
        x = self.decoder(x)
        # Ensure output matches requested image size
        if x.shape[-1] != self.image_size:
            x = nn.functional.interpolate(
                x, 
                size=(self.image_size, self.image_size), 
                mode='bilinear', 
                align_corners=False
            )
        # Return the reconstructed image
        return x


class Autoencoder(nn.Module):
    """
    Full Autoencoder = ConvEncoder + ConvDecoder.

    Args:
        in_channels : image channels
        latent_dim  : size of the latent space
        image_size  : spatial size of the input/output image

    Test checks:
        - `encode(x)` returns a tensor of shape (B, latent_dim)
        - `decode(z)` returns a tensor of shape (B, in_channels, image_size, image_size)
        - `forward(x)` returns a tensor of the SAME shape as x
        - Reconstruction loss (MSE) is finite and differentiable
    """

    def __init__(self, in_channels: int = 1, latent_dim: int = 128, image_size: int = 28):
        super().__init__()
        # TODO: Instantiate self.encoder (ConvEncoder) and self.decoder (ConvDecoder)
        # raise NotImplementedError("Implement Autoencoder.__init__")
        # Instantiate the encoder and decoder
        self.encoder = ConvEncoder(
            in_channels, 
            latent_dim, 
            image_size
        )
        self.decoder = ConvDecoder(
            in_channels,
            latent_dim,
            image_size
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: Return latent vector z
        # raise NotImplementedError("Implement Autoencoder.encode")
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        # TODO: Return reconstructed image
        # raise NotImplementedError("Implement Autoencoder.decode")
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: Encode then decode; return reconstruction
        # raise NotImplementedError("Implement Autoencoder.forward")
        z = self.encode(x)
        x_recon = self.decode(z)
        return x_recon

    def generate_variation(self, x: torch.Tensor, noise_scale: float = 0.1) -> torch.Tensor:
        """
        Generate an image variation by adding Gaussian noise to the latent vector.

        Steps:
            1. Encode x to get z
            2. Add Gaussian noise: z_noisy = z + noise_scale * randn_like(z)
            3. Decode z_noisy and return

        Test checks:
            - Output shape == x.shape
            - Output is different from x (noise was added)
        """
        # TODO: Implement variation generation
        # raise NotImplementedError("Implement Autoencoder.generate_variation")
        z = self.encode(x)
        z_noisy = z + noise_scale * torch.randn_like(z)
        x_variation = self.decode(z_noisy)
        return x_variation
