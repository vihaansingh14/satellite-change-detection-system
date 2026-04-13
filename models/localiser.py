import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super(DecoderBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels + skip_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=True)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        return x

class ResNet34UNet(nn.Module):
    def __init__(self, n_classes=1):
        super(ResNet34UNet, self).__init__()
        
        # Load pre-trained ResNet34
        resnet = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
        
        # Encoder parts
        self.base_layers = list(resnet.children())
        
        self.layer0 = nn.Sequential(*self.base_layers[:3]) # input -> 64 (1/2 size)
        self.layer0_pool = self.base_layers[3]            # pool -> 64 (1/4 size)
        
        self.layer1 = self.base_layers[4] # -> 64 (1/4 size)
        self.layer2 = self.base_layers[5] # -> 128 (1/8 size)
        self.layer3 = self.base_layers[6] # -> 256 (1/16 size)
        self.layer4 = self.base_layers[7] # -> 512 (1/32 size)
        
        # Decoder parts
        # in_channels = previous_layer_channels, skip_channels = skip_connection_channels
        self.up4 = DecoderBlock(512, 256, 256) # 1/32 -> 1/16
        self.up3 = DecoderBlock(256, 128, 128) # 1/16 -> 1/8
        self.up2 = DecoderBlock(128, 64, 64)   # 1/8 -> 1/4
        self.up1 = DecoderBlock(64, 64, 64)    # 1/4 -> 1/2
        
        # Final upsampling and output
        self.final_up = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.final_conv = nn.Conv2d(32, n_classes, kernel_size=1)

    def forward(self, x):
        # Encoder
        x0 = self.layer0(x)       # (N, 64, H/2, W/2)
        x0_p = self.layer0_pool(x0) # (N, 64, H/4, W/4)
        
        x1 = self.layer1(x0_p)    # (N, 64, H/4, W/4)
        x2 = self.layer2(x1)      # (N, 128, H/8, W/8)
        x3 = self.layer3(x2)      # (N, 256, H/16, W/16)
        x4 = self.layer4(x3)      # (N, 512, H/32, W/32)
        
        # Decoder with skip connections
        d4 = self.up4(x4, x3)     # (N, 256, H/16, W/16)
        d3 = self.up3(d4, x2)     # (N, 128, H/8, W/8)
        d2 = self.up2(d3, x1)     # (N, 64, H/4, W/4)
        d1 = self.up1(d2, x0)     # (N, 64, H/2, W/2)
        
        # Final
        out = self.final_up(d1)   # (N, 32, H, W)
        out = self.final_conv(out) # (N, 1, H, W)
        
        return out

if __name__ == "__main__":
    # Test the model
    model = ResNet34UNet(n_classes=1)
    x = torch.randn(1, 3, 1024, 1024)
    out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
