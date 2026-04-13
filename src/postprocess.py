import numpy as np
import cv2

def remove_small_objects(mask, min_size=64):
    """
    Removes small connected components from the binary mask.
    """
    # Assuming mask is 0-3 for damage, 4 for background
    # Create binary mask of buildings
    binary_mask = (mask < 4).astype(np.uint8)
    
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    
    output_mask = mask.copy()
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] < min_size:
            output_mask[labels == i] = 4 # set to background
            
    return output_mask

def smooth_mask(mask, kernel_size=3):
    """
    Applies morphological operations to smooth building boundaries.
    """
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    
    # We do this class-wise or on binary then apply back?
    # Better to do on binary to preserve locations
    binary_mask = (mask < 4).astype(np.uint8)
    
    # Morphological closing to fill small holes
    smoothed_binary = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
    
    output_mask = mask.copy()
    # If a pixel was background but now building, what damage to assign? 
    # Usually we don't want to create new buildings, just clean existing.
    # So we'll just mask the existing one.
    output_mask[smoothed_binary == 0] = 4
    
    return output_mask

def postprocess_prediction(mask):
    """
    Complete post-processing pipeline.
    """
    mask = remove_small_objects(mask)
    mask = smooth_mask(mask)
    return mask
