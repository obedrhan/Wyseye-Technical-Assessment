import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------
# Double Convolution Block
# ----------------------------------------------------------------
class DoubleConv(nn.Module):
    """
    A sequence of two convolutional layers each followed by
    BatchNorm and ReLU activation. This is the basic building block
    used throughout the UNet encoder/decoder.
    """
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


# ----------------------------------------------------------------
# UNet Model
# ----------------------------------------------------------------
class UNet(nn.Module):
    """
    A standard UNet architecture for semantic segmentation.

    Structure:
      - Encoder: stacked convolution + pooling to reduce spatial size
      - Bottleneck: deepest feature representation
      - Decoder: upsample + concatenate with skip connections
      - Head: 1x1 convolution to produce class logits
    """
    def __init__(self, in_channels=3, num_classes=6, base=64):
        super().__init__()

        # ----------------------------------------------------------------
        # Encoder path: each block downsamples spatial resolution
        # ----------------------------------------------------------------
        self.enc1 = DoubleConv(in_channels, base)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = DoubleConv(base, base * 2)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = DoubleConv(base * 2, base * 4)
        self.pool3 = nn.MaxPool2d(2)
        self.enc4 = DoubleConv(base * 4, base * 8)
        self.pool4 = nn.MaxPool2d(2)

        # ----------------------------------------------------------------
        # Bottleneck (deepest level)
        # ----------------------------------------------------------------
        self.bottleneck = DoubleConv(base * 8, base * 16)

        # ----------------------------------------------------------------
        # Decoder path: upsample and decode features
        # ----------------------------------------------------------------
        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, stride=2)
        self.dec4 = DoubleConv(base * 16, base * 8)

        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = DoubleConv(base * 8, base * 4)

        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = DoubleConv(base * 4, base * 2)

        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = DoubleConv(base * 2, base)

        # ----------------------------------------------------------------
        # Final classification head
        # ----------------------------------------------------------------
        self.head = nn.Conv2d(base, num_classes, kernel_size=1)

    def forward(self, x):
        """
        Forward pass of the UNet:
          1) Pass through encoder blocks and store skip connections
          2) Process through bottleneck
          3) Up-sample and concatenate with corresponding encoder output
          4) Produce final logits
        """
        # Encoder with skip connections
        e1 = self.enc1(x)                   # first feature representation
        e2 = self.enc2(self.pool1(e1))      # downsample & feature extract
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))

        # Bottleneck layer
        b = self.bottleneck(self.pool4(e4))

        # ----------------------------------------------------------------
        # Decoder with upsampling and skip connections
        # ----------------------------------------------------------------
        d4 = self.up4(b)                    # upsample
        d4 = torch.cat([d4, e4], dim=1)     # concatenate skip
        d4 = self.dec4(d4)                  # decode

        d3 = self.up3(d4)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)

        # ----------------------------------------------------------------
        # Output logits
        # ----------------------------------------------------------------
        logits = self.head(d1)  # output has shape [B, num_classes, H, W]
        return logits
