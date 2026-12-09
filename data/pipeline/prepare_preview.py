import os
import shutil
import random
from pathlib import Path

# Configuration
BASE_DIR = Path(r"g:\My Drive\Pest Detection")
TRAIN_DIR = BASE_DIR / "dataset" / "train"
PREVIEW_BASE_DIR = BASE_DIR / "images" / "app_preview_images"

def prepare_preview_images(sample_size=20):
    if not TRAIN_DIR.exists():
        print(f"Error: Train directory not found at {TRAIN_DIR}")
        return

    print(f"Creating preview images at: {PREVIEW_BASE_DIR}")
    
    # Ensure preview base directory exists
    if not PREVIEW_BASE_DIR.exists():
        PREVIEW_BASE_DIR.mkdir(parents=True, exist_ok=True)

    # Get list of pest classes (folders in train)
    pest_classes = [d for d in TRAIN_DIR.iterdir() if d.is_dir()]
    
    if not pest_classes:
        print("No pest classes found in train directory.")
        return

    for pest_dir in pest_classes:
        pest_name = pest_dir.name
        target_dir = PREVIEW_BASE_DIR / pest_name
        
        # Create target folder
        target_dir.mkdir(parents=True, exist_ok=True)
        
        # Get all images in the train folder for this pest
        all_images = [f for f in pest_dir.iterdir() if f.is_file()]
        
        if not all_images:
            print(f"  Skipping {pest_name}: No images found.")
            continue

        # Determine how many to pick
        to_pick = min(len(all_images), sample_size)
        
        # Select random images
        selected_images = random.sample(all_images, to_pick)
        
        print(f"  Processing {pest_name}: Copying {to_pick} images...")
        
        # Copy them
        for img_path in selected_images:
            try:
                shutil.copy2(img_path, target_dir / img_path.name)
            except Exception as e:
                print(f"    Error copying {img_path.name}: {e}")

    print("\nPreview images prepared successfully.")

if __name__ == "__main__":
    prepare_preview_images(20)
