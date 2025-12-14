import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, resnet34

# ----------------------------------------------------------------
# ASPP-lite Module
# ----------------------------------------------------------------
class ASPPLite(nn.Module):
    """
    A lightweight version of Atrous Spatial Pyramid Pooling.
    Collects multi-scale features by applying convolutions with
    different dilation rates, then projects to a unified channel count.
    """
    def __init__(self, in_ch, out_ch):
        super().__init__()

        # 1x1 convolution reduces channel dimension
        self.conv1 = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        # 3x3 convolutions with increasing dilation
        self.conv3_1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, dilation=1, bias=False)
        self.conv3_2 = nn.Conv2d(in_ch, out_ch, 3, padding=2, dilation=2, bias=False)
        self.conv3_4 = nn.Conv2d(in_ch, out_ch, 3, padding=4, dilation=4, bias=False)

        # BatchNorm for combined channels
        self.bn = nn.BatchNorm2d(out_ch * 4)
        # Project concatenated features down to out_ch
        self.proj = nn.Conv2d(out_ch * 4, out_ch, 1)

    def forward(self, x):
        # Apply each convolution branch
        a = self.conv1(x)
        b = self.conv3_1(x)
        c = self.conv3_2(x)
        d = self.conv3_4(x)

        # Concatenate along channel dimension
        y = torch.cat([a, b, c, d], dim=1)

        # Normalize and activate
        y = self.bn(y)
        y = F.relu(y, inplace=True)

        # Project to desired channel count
        return self.proj(y)


# ----------------------------------------------------------------
# ResNet-based Semantic Segmentation Model
# ----------------------------------------------------------------
class ResNetSeg(nn.Module):
    """
    A simple segmentation network composed of:
    - A ResNet encoder (backbone)
    - An ASPP-lite head
    - Final classifier + upsampling to input size
    """
    def __init__(self, backbone="resnet18", num_classes=6, pretrained=True):
        super().__init__()

        # Select backbone architecture
        if backbone == "resnet34":
            m = resnet34(weights="DEFAULT" if pretrained else None)
            out_ch = 512  # ResNet34 final spatial channel dimension
        else:
            # Default to ResNet18
            m = resnet18(weights="DEFAULT" if pretrained else None)
            out_ch = 512  # ResNet18 final spatial channel dimension

        # ----------------------------------------------------------------
        # Encoder: copy blocks from pretrained ResNet
        # ----------------------------------------------------------------
        # The stem applies initial conv, batchnorm, relu, and pooling
        self.stem = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool)
        # Standard ResNet residual blocks
        self.layer1 = m.layer1
        self.layer2 = m.layer2
        self.layer3 = m.layer3
        self.layer4 = m.layer4

        # ----------------------------------------------------------------
        # Segmentation head / decoder
        # ----------------------------------------------------------------
        # ASPP-lite aggregates multi-scale context
        self.aspp = ASPPLite(out_ch, 256)
        # Final 1x1 convolution yields raw logits for each class
        self.cls = nn.Conv2d(256, num_classes, 1)

    def forward(self, x):
        """
        Forward pass of the segmentation network.
        1) Apply ResNet encoder to reduce spatial size
        2) Apply ASPP-lite head
        3) Produce logits and upsample to original size
        """
        # Save original spatial dimensions
        H, W = x.shape[-2:]

        # Encoder spatial downsampling
        x = self.stem(x)      # output stride 4
        x = self.layer1(x)    # output stride 4
        x = self.layer2(x)    # output stride 8
        x = self.layer3(x)    # output stride 16
        x = self.layer4(x)    # output stride 32

        # Head and class prediction
        x = self.aspp(x)      # [B,256,H/32,W/32]
        x = self.cls(x)       # [B,num_classes,H/32,W/32]

        # Upsample logits to original input resolution
        x = F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False)
        return x
