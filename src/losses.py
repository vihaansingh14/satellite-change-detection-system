import torch
import torch.nn as nn
import torch.nn.functional as F

class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        if logits.shape[1] > 1:
            # Multiclass case
            probs = F.softmax(logits, dim=1)
            targets_one_hot = F.one_hot(targets, num_classes=logits.shape[1]).permute(0, 3, 1, 2).float()
        else:
            # Binary case
            probs = torch.sigmoid(logits)
            targets_one_hot = targets.float()

        dims = (0, 2, 3)
        intersection = torch.sum(probs * targets_one_hot, dims)
        cardinality = torch.sum(probs + targets_one_hot, dims)
        
        dice_score = (2. * intersection + self.smooth) / (cardinality + self.smooth)
        return 1 - dice_score.mean()

class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(logits, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt)**self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class XView2CombinedLoss(nn.Module):
    """
    Combined Loss for xView2 Training.
    Combines Focal Loss and Dice Loss to handle class imbalance.
    """
    def __init__(self, focal_alpha=1, focal_gamma=2, dice_smooth=1.0, weight_focal=1.0, weight_dice=1.0):
        super(XView2CombinedLoss, self).__init__()
        self.focal = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        self.dice = DiceLoss(smooth=dice_smooth)
        self.weight_focal = weight_focal
        self.weight_dice = weight_dice

    def forward(self, logits, targets):
        f_loss = self.focal(logits, targets)
        d_loss = self.dice(logits, targets)
        return self.weight_focal * f_loss + self.weight_dice * d_loss
