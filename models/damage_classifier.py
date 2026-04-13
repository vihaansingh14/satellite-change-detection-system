import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super(DecoderBlock, self).__init__()
        # Siamese skip connections will double the skip channels (pre + post)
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

class SiameseResNet34UNet(nn.Module):
    """
    Siamese U-Net with shared ResNet34 encoder.
    Processes pre-disaster and post-disaster images to classify building damage.
    """
    def __init__(self, n_classes=5):
        super(SiameseResNet34UNet, self).__init__()
        
        # Shared Encoder
        resnet = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
        self.base_layers = list(resnet.children())
        
        self.layer0 = nn.Sequential(*self.base_layers[:3]) # -> 64 (1/2 size)
        self.layer0_pool = self.base_layers[3]            # -> 64 (1/4 size)
        self.layer1 = self.base_layers[4]                 # -> 64 (1/4 size)
        self.layer2 = self.base_layers[5]                 # -> 128 (1/8 size)
        self.layer3 = self.base_layers[6]                 # -> 256 (1/16 size)
        self.layer4 = self.base_layers[7]                 # -> 512 (1/32 size)
        
        # Siamese Bottleneck: Concatenate pre and post layer4 features
        # 512 + 512 = 1024 channels
        self.bottleneck_conv = nn.Conv2d(1024, 512, kernel_size=3, padding=1)
        
        # Decoder 
        # Skip connections will concatenate: [Upsampled, (pre_skip - post_skip)] or [Upsampled, pre_skip, post_skip]
        # We'll use absolute difference for skip connections as it's common for change detection
        self.up4 = DecoderBlock(512, 256, 256) # 1/32 -> 1/16
        self.up3 = DecoderBlock(256, 128, 128) # 1/16 -> 1/8
        self.up2 = DecoderBlock(128, 64, 64)   # 1/8 -> 1/4
        self.up1 = DecoderBlock(64, 64, 64)    # 1/4 -> 1/2
        
        # Final output
        self.final_up = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.final_conv = nn.Conv2d(32, n_classes, kernel_size=1)

    def encode(self, x):
        e0 = self.layer0(x)
        e0_p = self.layer0_pool(e0)
        e1 = self.layer1(e0_p)
        e2 = self.layer2(e1)
        e3 = self.layer3(e2)
        e4 = self.layer4(e3)
        return e0, e1, e2, e3, e4

    def forward(self, x_pre, x_post):
        # Shared Encoder for Pre and Post
        pre0, pre1, pre2, pre3, pre4 = self.encode(x_pre)
        post0, post1, post2, post3, post4 = self.encode(x_post)
        
        # Bottleneck
        # Concatenate pre and post deep features
        bottleneck = torch.cat([pre4, post4], dim=1) # 1024 channels
        x = F.relu(self.bottleneck_conv(bottleneck)) # back to 512
        
        # Decoder with Diff Skip Connections
        # We use the absolute difference between pre and post features for skips
        # This highlights the "change" in buildings
        d4 = self.up4(x, torch.abs(pre3 - post3))
        d3 = self.up3(d4, torch.abs(pre2 - post2))
        d2 = self.up2(d3, torch.abs(pre1 - post1))
        d1 = self.up1(d2, torch.abs(pre0 - post0))
        
        # Final output
        out = self.final_up(d1)
        out = self.final_conv(out)
        
        return out

if __name__ == "__main__":
    # Test the model
    model = SiameseResNet34UNet(n_classes=5)
    x_pre = torch.randn(1, 3, 1024, 1024)
    x_post = torch.randn(1, 3, 1024, 1024)
    out = model(x_pre, x_post)
    print(f"Pre shape: {x_pre.shape}, Post shape: {x_post.shape}")
    print(f"Output shape: {out.shape} (5 classes)")
