import os
import csv
import logging
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

# Configuration
BASE_DIR = Path(r"g:\My Drive\Pest Detection")
OUTPUT_BASE_DIR = BASE_DIR / "images"
LOG_FILE = OUTPUT_BASE_DIR / "download_report.log"
MAX_WORKERS = 10  # Adjust based on connection speed and Drive limits

# Ensure output directory exists
OUTPUT_BASE_DIR.mkdir(exist_ok=True)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE, encoding='utf-8'),
        logging.StreamHandler()
    ]
)

def download_image(url, target_path, pest_name):
    """Downloads an image from a URL to a target path."""
    try:
        # Some URLs might not have an extension or might be weird, 
        # but the multimedia.txt says format is image/jpeg usually.
        # We'll just trust the target_path provided by the caller.
        
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'}
        req = urllib.request.Request(url, headers=headers)
        
        with urllib.request.urlopen(req, timeout=15) as response, open(target_path, 'wb') as out_file:
            out_file.write(response.read())
        return True, None
    except Exception as e:
        return False, str(e)

def process_pest_folder(pest_folder_path):
    pest_name = pest_folder_path.name
    multimedia_file = pest_folder_path / "multimedia.txt"
    
    if not multimedia_file.exists():
        return
    
    pest_output_dir = OUTPUT_BASE_DIR / pest_name
    pest_output_dir.mkdir(exist_ok=True)
    
    logging.info(f"Processing pest: {pest_name}")
    
    urls_to_download = []
    
    try:
        with open(multimedia_file, 'r', encoding='utf-8') as f:
            # The file is tab-separated
            reader = csv.DictReader(f, delimiter='\t')
            for row in reader:
                gbif_id = row.get('gbifID', 'unknown')
                url = row.get('identifier')
                if url and url.startswith('http'):
                    # Create a filename. Using gbifID and a bit of URL hash/suffix to avoid collisions
                    # Some entries have the same gbifID but different images.
                    url_hash = str(abs(hash(url)))[:8]
                    ext = ".jpg"
                    if ".png" in url.lower(): ext = ".png"
                    elif ".webp" in url.lower(): ext = ".webp"
                    
                    filename = f"{gbif_id}_{url_hash}{ext}"
                    target_path = pest_output_dir / filename
                    
                    if not target_path.exists():
                        urls_to_download.append((url, target_path))
    except Exception as e:
        logging.error(f"Error reading {multimedia_file}: {e}")
        return

    if not urls_to_download:
        logging.info(f"No new images to download for {pest_name}")
        return

    logging.info(f"Found {len(urls_to_download)} images for {pest_name}. Starting download...")
    
    success_count = 0
    failure_count = 0
    
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_url = {executor.submit(download_image, url, path, pest_name): (url, path) for url, path in urls_to_download}
        
        for future in future_to_url:
            url, path = future_to_url[future]
            success, error_msg = future.result()
            if success:
                success_count += 1
            else:
                failure_count += 1
                logging.error(f"Failed to download {url} for {pest_name}: {error_msg}")
    
    logging.info(f"Finished {pest_name}: {success_count} succeeded, {failure_count} failed.")

try:
    from pest_priorities import PEST_PRIORITIES
except ImportError:
    PEST_PRIORITIES = {}

def main():
    start_time = time.time()
    logging.info("Starting pest image download script...")
    
    if PEST_PRIORITIES:
        logging.info(f"Loaded priorities for {len(PEST_PRIORITIES)} pests.")
    
    # Iterate through all folders in BASE_DIR
    folders = [d for d in BASE_DIR.iterdir() if d.is_dir() and d.name != "images" and not d.name.startswith(".")]
    
    # Sort folders by priority (1 is highest, no priority is last)
    folders.sort(key=lambda x: PEST_PRIORITIES.get(x.name, 999))
    
    for item in folders:
        prio = PEST_PRIORITIES.get(item.name, "N/A")
        logging.info(f"--- Queue: {item.name} (Priority: {prio}) ---")
        process_pest_folder(item)
            
    end_time = time.time()
    duration = end_time - start_time
    logging.info(f"Script completed in {duration:.2f} seconds.")

if __name__ == "__main__":
    main()
