import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import wandb
import numpy as np

import config
from src.dataset import get_dataloaders
from models.localiser import ResNet34UNet

# Custom Dice Loss
class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        logits = torch.sigmoid(logits)
        
        # Flatten
        logits = logits.view(-1)
        targets = targets.view(-1)
        
        intersection = (logits * targets).sum()
        dice = (2. * intersection + self.smooth) / (logits.sum() + targets.sum() + self.smooth)
        
        return 1 - dice

def train_one_epoch(model, loader, optimizer, criterion_bce, criterion_dice, device):
    model.train()
    total_loss = 0
    
    for batch in tqdm(loader, desc="Training"):
        # Localization only uses pre-disaster image
        images = batch['pre_image'].to(device)
        masks = batch['mask'].to(device)
        
        # Convert multiclass mask to binary for localization
        # Logic: any class < 4 is a building (0,1,2,3 are damage, 4 is background)
        binary_masks = (masks < 4).float().unsqueeze(1)
        
        optimizer.zero_grad()
        outputs = model(images)
        
        loss_bce = criterion_bce(outputs, binary_masks)
        loss_dice = criterion_dice(outputs, binary_masks)
        loss = loss_bce + loss_dice
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
    return total_loss / len(loader)

def validate(model, loader, criterion_bce, criterion_dice, device):
    model.eval()
    total_loss = 0
    dice_scores = []
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Validating"):
            images = batch['pre_image'].to(device)
            masks = batch['mask'].to(device)
            binary_masks = (masks < 4).float().unsqueeze(1)
            
            outputs = model(images)
            
            loss_bce = criterion_bce(outputs, binary_masks)
            loss_dice = criterion_dice(outputs, binary_masks)
            loss = loss_bce + loss_dice
            total_loss += loss.item()
            
            # Calculate Dice Score
            preds = torch.sigmoid(outputs) > 0.5
            intersection = (preds * binary_masks).sum().item()
            score = (2. * intersection + 1.0) / (preds.sum().item() + binary_masks.sum().item() + 1.0)
            dice_scores.append(score)
            
    return total_loss / len(loader), np.mean(dice_scores)

def main(limit=None, epochs=None, lr=None):
    # Initialize WandB
    if config.WANDB_PROJECT:
        wandb.init(project=config.WANDB_PROJECT, name="stage1_localization", config={
            "limit": limit,
            "epochs": epochs or config.EPOCHS,
            "lr": lr or config.LEARNING_RATE
        })
    
    # Device
    device = config.DEVICE
    print(f"Using device: {device}")
    
    # Dataloaders
    train_loader, val_loader = get_dataloaders(limit=limit)
    
    # Model
    model = ResNet34UNet(n_classes=1).to(device)
    
    # Loss & Optimizer
    criterion_bce = nn.BCEWithLogitsLoss()
    criterion_dice = DiceLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr or config.LEARNING_RATE)
    
    # Training Loop
    best_dice = 0
    os.makedirs(config.CHECKPOINT_PATH, exist_ok=True)
    
    num_epochs = epochs or config.EPOCHS
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion_bce, criterion_dice, device)
        val_loss, val_dice = validate(model, val_loader, criterion_bce, criterion_dice, device)
        
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Dice: {val_dice:.4f}")
        
        if config.WANDB_PROJECT:
            wandb.log({
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_dice": val_dice
            })
            
        # Save checkpiont
        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), os.path.join(config.CHECKPOINT_PATH, "stage1_localizer_best.pth"))
            print(f"Saved checkpoint with Dice: {val_dice:.4f}")

if __name__ == "__main__":
    main()
