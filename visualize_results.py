import os
import torch
import cv2
import matplotlib.pyplot as plt
import numpy as np
from glob import glob
import random
from tqdm import tqdm

import config
from inference import XView2Inference

def plot_comparison(pre_img, post_img, gt_mask, pred_mask, save_path):
    """
    Plots Pre-disaster, Post-disaster, Ground Truth, and Prediction.
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 15))
    
    # 1. Pre-disaster
    axes[0, 0].imshow(cv2.cvtColor(pre_img, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("Pre-Disaster Image")
    axes[0, 0].axis('off')
    
    # 2. Post-disaster
    axes[0, 1].imshow(cv2.cvtColor(post_img, cv2.COLOR_BGR2RGB))
    axes[0, 1].set_title("Post-Disaster Image")
    axes[0, 1].axis('off')
    
    # Define Colormap for Damage (xView2 colors)
    # 0: No Damage (Green), 1: Minor (Blue), 2: Major (Orange), 3: Destroyed (Red), 4: Background (Black)
    cmap = {
        0: [0, 255, 0],    # Green
        1: [0, 0, 255],    # Blue
        2: [255, 165, 0],  # Orange
        3: [255, 0, 0],    # Red
        4: [0, 0, 0]       # Black
    }
    
    def mask_to_color(mask):
        h, w = mask.shape
        color_img = np.zeros((h, w, 3), dtype=np.uint8)
        for c, color in cmap.items():
            color_img[mask == c] = color
        return color_img

    # 3. Ground Truth
    axes[1, 0].imshow(mask_to_color(gt_mask))
    axes[1, 0].set_title("Ground Truth (Building Damage)")
    axes[1, 0].axis('off')
    
    # 4. Prediction
    axes[1, 1].imshow(mask_to_color(pred_mask))
    axes[1, 1].set_title("Model Prediction")
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def main(n_samples=5):
    device = config.DEVICE
    localizer_ckpt = os.path.join(config.CHECKPOINT_PATH, "stage1_localizer_best.pth")
    classifier_ckpt = os.path.join(config.CHECKPOINT_PATH, "stage2_damage_best.pth")
    
    if not os.path.exists(localizer_ckpt) or not os.path.exists(classifier_ckpt):
        print("Checkpoints not found! Please train the models first.")
        return

    infer = XView2Inference(localizer_ckpt, classifier_ckpt, device)
    
    # Use Validation images for evaluation
    images = sorted(glob(os.path.join(config.TRAIN_PATH, "images", "*_pre_disaster.png")))
    masks = sorted(glob(os.path.join(config.TRAIN_PATH, "masks", "*_post_disaster.png")))
    
    combined = list(zip(images, masks))
    random.shuffle(combined)
    samples = combined[:n_samples]
    
    visual_dir = os.path.join("logs", "visuals")
    os.makedirs(visual_dir, exist_ok=True)
    
    print(f"Generating {n_samples} qualitative comparison sheets...")
    for i, (pre_path, gt_path) in enumerate(tqdm(samples)):
        post_path = pre_path.replace("_pre_disaster.png", "_post_disaster.png")
        
        pre_img = cv2.imread(pre_path)
        post_img = cv2.imread(post_path)
        gt_mask = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
        
        # Run inference
        pred_mask = infer.predict_windowed(pre_path, post_path)
        
        save_path = os.path.join(visual_dir, f"sample_{i}_evaluation.png")
        plot_comparison(pre_img, post_img, gt_mask, pred_mask, save_path)

if __name__ == "__main__":
    main()
