import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF
import random
from glob import glob
import config

class XView2Dataset(Dataset):
    """
    Dataset class for xView2/xBD satellite imagery.
    Loads paired pre-disaster and post-disaster images and their corresponding damage mask.
    """
    def __init__(self, data_root, split='train', transform=None, limit=None):
        self.data_root = data_root
        self.split = split
        self.transform = transform
        
        self.image_dir = os.path.join(data_root, "images")
        self.mask_dir = os.path.join(data_root, "masks")
        
        # Get all post-disaster images
        self.post_image_paths = sorted(glob(os.path.join(self.image_dir, "*_post_disaster.png")))
        
        if limit:
            self.post_image_paths = self.post_image_paths[:limit]
            
        self.samples = []
        
        for post_path in self.post_image_paths:
            base_name = os.path.basename(post_path)
            pre_path = post_path.replace("_post_disaster.png", "_pre_disaster.png")
            mask_path = os.path.join(self.mask_dir, base_name)
            
            if os.path.exists(pre_path) and os.path.exists(mask_path):
                self.samples.append({
                    "pre": pre_path,
                    "post": post_path,
                    "mask": mask_path
                })
        
        print(f"Loaded {len(self.samples)} samples for split: {split}")

    def __len__(self):
        return len(self.samples)

    def apply_transforms(self, pre_img, post_img, mask):
        # Resize to config size
        pre_img = cv2.resize(pre_img, (config.IMAGE_SIZE, config.IMAGE_SIZE))
        post_img = cv2.resize(post_img, (config.IMAGE_SIZE, config.IMAGE_SIZE))
        mask = cv2.resize(mask, (config.IMAGE_SIZE, config.IMAGE_SIZE), interpolation=cv2.INTER_NEAREST)

        if self.split == 'train':
            # Horizontal Flip
            if random.random() > 0.5:
                pre_img = cv2.flip(pre_img, 1)
                post_img = cv2.flip(post_img, 1)
                mask = cv2.flip(mask, 1)
            
            # Vertical Flip
            if random.random() > 0.5:
                pre_img = cv2.flip(pre_img, 0)
                post_img = cv2.flip(post_img, 0)
                mask = cv2.flip(mask, 0)
                
            # Random Rotate 90
            rotate_code = random.choice([None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE])
            if rotate_code is not None:
                pre_img = cv2.rotate(pre_img, rotate_code)
                post_img = cv2.rotate(post_img, rotate_code)
                mask = cv2.rotate(mask, rotate_code)

        # Convert to Tensor and Normalize
        pre_img = TF.to_tensor(pre_img)
        post_img = TF.to_tensor(post_img)
        
        # Mask: Long tensor for CrossEntropyLoss
        mask = torch.from_numpy(mask).long()
        
        # Normalize images (ImageNet stats)
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        pre_img = TF.normalize(pre_img, mean=mean, std=std)
        post_img = TF.normalize(post_img, mean=mean, std=std)
        
        return pre_img, post_img, mask

    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        pre_img = cv2.imread(sample['pre'])
        pre_img = cv2.cvtColor(pre_img, cv2.COLOR_BGR2RGB)
        
        post_img = cv2.imread(sample['post'])
        post_img = cv2.cvtColor(post_img, cv2.COLOR_BGR2RGB)
        
        mask = cv2.imread(sample['mask'], cv2.IMREAD_GRAYSCALE)
        
        pre_tensor, post_tensor, mask_tensor = self.apply_transforms(pre_img, post_img, mask)
        
        return {
            "pre_image": pre_tensor,
            "post_image": post_tensor,
            "mask": mask_tensor
        }

def get_dataloaders(batch_size=None, limit=None):
    """
    Creates train and validation dataloaders.
    """
    if batch_size is None:
        batch_size = config.BATCH_SIZE
        
    train_dataset = XView2Dataset(config.TRAIN_PATH, split='train', limit=limit)
    
    # Split train into train/val (80/20)
    train_size = int(0.8 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_subset, val_subset = torch.utils.data.random_split(train_dataset, [train_size, val_size])
    
    # Update split flag for val_subset (optional but good for consistency)
    val_subset.dataset.split = 'val' 

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=0) # num_workers=0 for Windows stability
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    return train_loader, val_loader

if __name__ == "__main__":
    # Quick test
    train_loader, val_loader = get_dataloaders(batch_size=2)
    batch = next(iter(train_loader))
    print(f"Pre-image shape: {batch['pre_image'].shape}")
    print(f"Post-image shape: {batch['post_image'].shape}")
    print(f"Mask shape: {batch['mask'].shape}")
    print(f"Unique mask values: {torch.unique(batch['mask'])}")
