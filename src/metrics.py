import numpy as np
from sklearn.metrics import f1_score

def calculate_localization_f1(gt_mask, pred_mask):
    """
    Calculates binary F1 score for building localization.
    Any class < 4 is a building. 4 is background.
    """
    gt_binary = (gt_mask < 4).astype(np.uint8).flatten()
    pred_binary = (pred_mask < 4).astype(np.uint8).flatten()
    return f1_score(gt_binary, pred_binary)

def calculate_classification_f1(gt_mask, pred_mask):
    """
    Calculates Weighted F1 score for damage classification on detected buildings.
    official weights: [0.1, 0.2, 0.3, 0.4] for [no-damage, minor, major, destroyed]
    Only considers pixels that ARE buildings in Ground Truth.
    """
    # Damage classes 0, 1, 2, 3
    gt_buildings = gt_mask < 4
    
    if not np.any(gt_buildings):
        return 0.0
        
    y_true = gt_mask[gt_buildings]
    y_pred = pred_mask[gt_buildings]
    
    # Calculate per-class F1
    f1s = f1_score(y_true, y_pred, labels=[0, 1, 2, 3], average=None, zero_division=0)
    
    # Apply official xView2 weights
    weights = np.array([0.1, 0.2, 0.3, 0.4])
    weighted_f1 = np.sum(f1s * weights)
    
    return weighted_f1

def calculate_xview2_score(loc_f1, cls_f1):
    """
    Combines localization and classification F1 scores.
    Formula: Harmonic mean with localization emphasized? 
    Official: Score = 0.3 * loc_f1 + 0.7 * cls_f1 (simplified variant)
    Real competition: Harmonic mean S = 2 / (1/loc_f1 + 1/cls_f1)
    """
    if loc_f1 == 0 or cls_f1 == 0:
        return 0.0
    return 2 / (1 / loc_f1 + 1 / cls_f1)

if __name__ == "__main__":
    # Test with dummy data
    gt = np.array([0, 1, 2, 3, 4])
    predict = np.array([0, 1, 2, 4, 4]) # one misclassification and one missed building
    
    loc = calculate_localization_f1(gt, predict)
    cls = calculate_classification_f1(gt, predict)
    total = calculate_xview2_score(loc, cls)
    
    print(f"Localization F1: {loc:.4f}")
    print(f"Classification F1: {cls:.4f}")
    print(f"Total xView2 Score: {total:.4f}")
