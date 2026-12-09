import os
import csv
import random
import urllib.request
from pathlib import Path

# Configuration
BASE_DIR = Path(r"g:\My Drive\Pest Detection")
STATS_CSV = BASE_DIR / "images" / "url_statistics.csv"
PREVIEW_BASE_DIR = BASE_DIR / "images" / "app_preview_images"

def download_preview_image(url, target_path):
    try:
        headers = {'User-Agent': 'Mozilla/5.0'}
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=10) as response:
            with open(target_path, 'wb') as f:
                f.write(response.read())
        return True
    except:
        return False

def prepare_minor_previews(sample_size=20):
    if not STATS_CSV.exists():
        print("Stats CSV not found.")
        return

    print(f"Downloading previews for minor classes into: {PREVIEW_BASE_DIR}")
    
    minor_classes = []
    with open(STATS_CSV, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            count = int(row['url_count'])
            if 0 < count < 1200:
                minor_classes.append(row['pest_name'])

    for name in minor_classes:
        target_dir = PREVIEW_BASE_DIR / name
        target_dir.mkdir(parents=True, exist_ok=True)
        
        # Check current count
        existing = len(list(target_dir.glob("*")))
        if existing >= sample_size:
            print(f"  {name} already has {existing} images. Skipping.")
            continue
            
        # Get URLs
        multimedia_file = BASE_DIR / name / "multimedia.txt"
        if not multimedia_file.exists():
            print(f"  {name}: multimedia.txt not found.")
            continue
            
        urls = []
        with open(multimedia_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f, delimiter='\t')
            for row in reader:
                url = row.get('identifier')
                if url and url.startswith('http'):
                    urls.append(url)
        
        if not urls:
            print(f"  {name}: No URLs found.")
            continue
            
        random.shuffle(urls)
        
        print(f"  Downloading {sample_size} previews for {name}...")
        downloaded = existing
        for url in urls:
            if downloaded >= sample_size:
                break
                
            url_hash = str(abs(hash(url)))[:8]
            target_path = target_dir / f"preview_{url_hash}.jpg"
            
            if download_preview_image(url, target_path):
                downloaded += 1
                print(f"    [{downloaded}/{sample_size}] Downloaded image.")
            
    print("\nMinor previews download complete.")

if __name__ == "__main__":
    prepare_minor_previews(20)
