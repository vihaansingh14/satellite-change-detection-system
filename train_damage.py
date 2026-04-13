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
from models.damage_classifier import SiameseResNet34UNet
from src.losses import XView2CombinedLoss

def train_one_epoch(model, loader, optimizer, criterion, device):
    """
    Trains the Siamese model for one epoch.
    """
    model.train()
    total_loss = 0
    
    for batch in tqdm(loader, desc="Training Damage"):
        x_pre = batch['pre_image'].to(device)
        x_post = batch['post_image'].to(device)
        masks = batch['mask'].to(device) # Classes 0-4
        
        optimizer.zero_grad()
        outputs = model(x_pre, x_post)
        
        loss = criterion(outputs, masks)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
    return total_loss / len(loader)

def validate(model, loader, criterion, device):
    """
    Validates the Siamese model.
    """
    model.eval()
    total_loss = 0
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Validating Damage"):
            x_pre = batch['pre_image'].to(device)
            x_post = batch['post_image'].to(device)
            masks = batch['mask'].to(device)
            
            outputs = model(x_pre, x_post)
            loss = criterion(outputs, masks)
            total_loss += loss.item()
            
    return total_loss / len(loader)

def main(limit=None, epochs=None, lr=None):
    # Initialize WandB
    if config.WANDB_PROJECT:
        wandb.init(project=config.WANDB_PROJECT, name="stage2_damage_classification", config={
            "limit": limit,
            "epochs": epochs or config.EPOCHS,
            "lr": lr or config.LEARNING_RATE
        })
    
    device = config.DEVICE
    print(f"Using device: {device}")
    
    # Load Dataloaders
    train_loader, val_loader = get_dataloaders(limit=limit)
    
    # Initialize Siamese Model
    model = SiameseResNet34UNet(n_classes=5).to(device)
    
    # Loss & Optimizer
    criterion = XView2CombinedLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr or config.LEARNING_RATE)
    
    best_loss = float('inf')
    os.makedirs(config.CHECKPOINT_PATH, exist_ok=True)
    
    print(f"Starting Stage 2 Training (Damage Classification)...")
    num_epochs = epochs or config.EPOCHS
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = validate(model, val_loader, criterion, device)
        
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        
        if config.WANDB_PROJECT:
            wandb.log({
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss
            })
            
        # Save best model
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), os.path.join(config.CHECKPOINT_PATH, "stage2_damage_best.pth"))
            print(f"Saved best damage model with Loss: {val_loss:.4f}")

if __name__ == "__main__":
    main()
