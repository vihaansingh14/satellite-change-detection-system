import os
import torch
import cv2
import numpy as np
from glob import glob
from tqdm import tqdm
import torchvision.transforms.functional as TF

import config
from models.localiser import ResNet34UNet
from models.damage_classifier import SiameseResNet34UNet

class XView2Inference:
    def __init__(self, localizer_path, classifier_path, device='cpu'):
        self.device = device
        
        # Load Localizer
        self.localizer = ResNet34UNet(n_classes=1).to(device)
        if os.path.exists(localizer_path):
            self.localizer.load_state_dict(torch.load(localizer_path, map_location=device))
        self.localizer.eval()
        
        # Load Classifier
        self.classifier = SiameseResNet34UNet(n_classes=5).to(device)
        if os.path.exists(classifier_path):
            self.classifier.load_state_dict(torch.load(classifier_path, map_location=device))
        self.classifier.eval()
        
        # Precompute Gaussian Window for blending
        self.window = self._create_gaussian_window(config.IMAGE_SIZE)

    def _create_gaussian_window(self, size, sigma=0.5):
        """Creates a 2D Gaussian window to weight central pixels higher than edges."""
        ax = np.linspace(-(size - 1) / 2., (size - 1) / 2., size)
        gauss = np.exp(-0.5 * np.square(ax) / np.square(sigma * size / 2.))
        kernel = np.outer(gauss, gauss)
        return torch.from_numpy(kernel).float().to(self.device).unsqueeze(0)

    def preprocess(self, img):
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = TF.to_tensor(img)
        img = TF.normalize(img, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        return img.unsqueeze(0).to(self.device)

    def run_tta(self, pre_img_tensor, post_img_tensor=None, mode='localizer'):
        """Simple TTA with flips."""
        results = []
        if mode == 'localizer':
            results.append(torch.sigmoid(self.localizer(pre_img_tensor)))
        else:
            results.append(torch.softmax(self.classifier(pre_img_tensor, post_img_tensor), dim=1))
            
        # Flips
        for dims in [[3], [2], [2, 3]]:
            pre_f = torch.flip(pre_img_tensor, dims)
            if mode == 'localizer':
                res_f = torch.flip(torch.sigmoid(self.localizer(pre_f)), dims)
                results.append(res_f)
            else:
                post_f = torch.flip(post_img_tensor, dims)
                res_f = torch.flip(torch.softmax(self.classifier(pre_f, post_f), dim=1), dims)
                results.append(res_f)
            
        return torch.stack(results).mean(0)

    def predict_windowed(self, pre_path, post_path, patch_size=1024, stride=512):
        """
        Sliding window inference with overlapping patches and Gaussian blending.
        """
        pre_img = cv2.imread(pre_path)
        post_img = cv2.imread(post_path)
        h, w = pre_img.shape[:2]
        
        # Initialize accumulation buffers
        loc_acc = torch.zeros((1, h, w)).to(self.device)
        dmg_acc = torch.zeros((5, h, w)).to(self.device)
        count_acc = torch.zeros((1, h, w)).to(self.device)
        
        # Pad image to handle edges if needed
        # (Assuming patches fit in h,w for xView2 1024x1024)
        
        for y in range(0, h - patch_size + 1, stride):
            for x in range(0, w - patch_size + 1, stride):
                pre_patch = pre_img[y:y+patch_size, x:x+patch_size]
                post_patch = post_img[y:y+patch_size, x:x+patch_size]
                
                pre_tensor = self.preprocess(pre_patch)
                post_tensor = self.preprocess(post_patch)
                
                with torch.no_grad():
                    # Accumulate Localization
                    loc_prob = self.run_tta(pre_tensor, mode='localizer') # (1, 1, H, W)
                    loc_acc[:, y:y+patch_size, x:x+patch_size] += loc_prob[0] * self.window
                    
                    # Accumulate Damage
                    dmg_prob = self.run_tta(pre_tensor, post_tensor, mode='classifier') # (1, 5, H, W)
                    dmg_acc[:, y:y+patch_size, x:x+patch_size] += dmg_prob[0] * self.window
                    
                    count_acc[:, y:y+patch_size, x:x+patch_size] += self.window
        
        # Divide by counts to get average probability
        loc_final = (loc_acc / count_acc).cpu().numpy()[0]
        dmg_final = (dmg_acc / count_acc).cpu().numpy()
        
        # Combine logic
        loc_mask = (loc_final > 0.5).astype(np.uint8)
        dmg_mask = np.argmax(dmg_final, axis=0).astype(np.uint8)
        
        final_mask = np.where(loc_mask == 1, dmg_mask, 4)
        return final_mask

def main(limit=None):
    device = config.DEVICE
    localizer_ckpt = os.path.join(config.CHECKPOINT_PATH, "stage1_localizer_best.pth")
    classifier_ckpt = os.path.join(config.CHECKPOINT_PATH, "stage2_damage_best.pth")
    
    infer = XView2Inference(localizer_ckpt, classifier_ckpt, device)
    
    test_images = sorted(glob(os.path.join(config.TEST_PATH, "images", "*_pre_disaster.png")))
    
    if limit:
        test_images = test_images[:limit]
        
    os.makedirs(config.PREDICTIONS_PATH, exist_ok=True)
    
    print(f"Running Advanced Sliding Window Inference on {len(test_images)} images...")
    for pre_path in tqdm(test_images):
        post_path = pre_path.replace("_pre_disaster.png", "_post_disaster.png")
        if not os.path.exists(post_path): continue
            
        # Using 1024 patch with 512 stride for baseline xView2 blocks
        # If images are 1024x1024, this effectively does 1 full pass if stride=1024, 
        # or overlapping patches if needed
        mask = infer.predict_windowed(pre_path, post_path, patch_size=config.IMAGE_SIZE, stride=config.IMAGE_SIZE//2)
        
        output_name = os.path.basename(pre_path).replace("_pre_disaster.png", "_prediction.png")
        cv2.imwrite(os.path.join(config.PREDICTIONS_PATH, output_name), mask)

if __name__ == "__main__":
    main()
