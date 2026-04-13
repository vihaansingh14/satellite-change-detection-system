import os
import json
import numpy as np
import cv2
from shapely import wkt
from tqdm import tqdm
from glob import glob
import config

# Mapping as requested by user in Phase 2
# 0=no damage, 1=minor, 2=major, 3=destroyed, 4=background
DAMAGE_MAPPING = {
    "no-damage": 0,
    "minor-damage": 1,
    "major-damage": 2,
    "destroyed": 3,
    "un-classified": 0 # Default to no-damage if unknown
}
BACKGROUND_VAL = 4

def create_mask(json_path, output_path, img_size=(1024, 1024)):
    """
    Reads a xView2 JSON label file and creates a PNG mask.
    """
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        # Initialize mask with background value
        mask = np.full(img_size, BACKGROUND_VAL, dtype=np.uint8)
        
        # Iterate through building polygons
        if 'features' in data and 'xy' in data['features']:
            for feat in data['features']['xy']:
                poly_wkt = feat['wkt']
                
                # Parse WKT
                # xView2 WKT format: POLYGON ((x1 y1, x2 y2, ...))
                # We can use shapely.wkt or a simple regex. shapely is safer.
                from shapely import wkt
                geom = wkt.loads(poly_wkt)
                
                # Get damage class
                # Properties exist in post-disaster JSONs
                if 'properties' in feat and 'subtype' in feat['properties']:
                    damage_str = feat['properties']['subtype']
                    damage_val = DAMAGE_MAPPING.get(damage_str, 0)
                else:
                    # Pre-disaster JSONs don't have damage subtypes, default to no-damage (0)
                    damage_val = 0
                
                # Convert geometry to opencv format
                if geom.geom_type == 'Polygon':
                    # Rounding to int for pixel coordinates
                    coords = np.array(geom.exterior.coords).astype(np.int32)
                    cv2.fillPoly(mask, [coords], int(damage_val))
                elif geom.geom_type == 'MultiPolygon':
                    for poly in geom.geoms:
                        coords = np.array(poly.exterior.coords).astype(np.int32)
                        cv2.fillPoly(mask, [coords], int(damage_val))
        
        # Save mask
        cv2.imwrite(output_path, mask)
        return True
    except Exception as e:
        print(f"Error processing {json_path}: {e}")
        return False

def process_split(split_root, split_name):
    """
    Processes all labels in a split (train, test, holdout).
    """
    label_dir = os.path.join(split_root, "labels")
    mask_dir = os.path.join(split_root, "masks")
    
    if not os.path.exists(label_dir):
        print(f"Skipping {split_name}: {label_dir} not found.")
        return

    os.makedirs(mask_dir, exist_ok=True)
    
    json_files = glob(os.path.join(label_dir, "*.json"))
    print(f"Found {len(json_files)} labeling files in {split_name}.")
    
    for json_path in tqdm(json_files, desc=f"Converting {split_name} Masks"):
        # Output filename: same as JSON but .png
        mask_name = os.path.basename(json_path).replace(".json", ".png")
        mask_path = os.path.join(mask_dir, mask_name)
        create_mask(json_path, mask_path)

if __name__ == "__main__":
    print("Starting JSON to PNG Mask Conversion...")
    
    # Process Train (data/archive/train/train)
    process_split(config.TRAIN_PATH, "Train")
    
    # Process Test (data/archive/test/test)
    # Note: official test set might not have labels folder
    process_split(config.TEST_PATH, "Test")
    
    # Check for Holdout (often a separate tier or folder)
    # We'll check if a holdout folder exists in DATA_ROOT_PATH
    holdout_path = os.path.join(config.DATA_ROOT_PATH, "holdout", "holdout")
    if os.path.exists(holdout_path):
        process_split(holdout_path, "Holdout")
    else:
        # Sometimes holdout is just a folder named 'holdout'
        holdout_path_alt = os.path.join(config.DATA_ROOT_PATH, "holdout")
        if os.path.exists(holdout_path_alt) and os.path.isdir(holdout_path_alt):
             process_split(holdout_path_alt, "Holdout")

    print("Mask conversion complete.")
