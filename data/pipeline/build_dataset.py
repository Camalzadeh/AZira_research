import os
import csv
import logging
import urllib.request
import json
from pathlib import Path
import time

# Configuration
BASE_DIR = Path(r"g:\My Drive\Pest Detection")
DATASET_DIR = BASE_DIR / "dataset"
LOG_DIR = DATASET_DIR / "logs"
STATS_CSV = BASE_DIR / "images" / "url_statistics.csv"
PROGRESS_FILE = LOG_DIR / "progress_state.json"

# Targets
MIN_URL_COUNT = 1200
TRAIN_TARGET = 1000
VAL_TARGET = 100
TEST_TARGET = 100
TRAIN_BATCH_SIZE = 10

def ensure_dir(path):
    """Robust directory creation to avoid issues with root of mapped drives."""
    try:
        if not path.exists():
            path.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        # If it fails, we try to create parents one by one but stop if we hit root issues
        parts = path.parts
        curr = Path(parts[0])
        for part in parts[1:]:
            curr = curr / part
            try:
                if not curr.exists():
                    curr.mkdir(exist_ok=False)
            except:
                pass

# Setup structure
ensure_dir(DATASET_DIR)
ensure_dir(LOG_DIR)
for split in ["train", "val", "test"]:
    ensure_dir(DATASET_DIR / split)

# Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_DIR / "dataset_build.log", encoding='utf-8'),
        logging.StreamHandler()
    ]
)

def get_url_generator(pest_folder_path, skip_until=0):
    """Returns a generator for image URLs from multimedia.txt, skipping already read lines."""
    multimedia_file = pest_folder_path / "multimedia.txt"
    if not multimedia_file.exists():
        return
    
    with open(multimedia_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for i, row in enumerate(reader):
            if i < skip_until:
                continue
            url = row.get('identifier')
            gbif_id = row.get('gbifID', 'unknown')
            if url and url.startswith('http'):
                yield (url, gbif_id, i)

def get_processed_files(pest_name):
    """Returns a set of filenames already existing in any split for this pest."""
    processed = set()
    for split in ["train", "val", "test"]:
        split_dir = DATASET_DIR / split / pest_name
        if split_dir.exists():
            for f in split_dir.iterdir():
                if f.is_file():
                    processed.add(f.name)
    return processed

def load_progress():
    if PROGRESS_FILE.exists():
        try:
            with open(PROGRESS_FILE, 'r') as f:
                return json.load(f)
        except:
            return {}
    return {}

def save_progress(state_map):
    progress = {}
    for name, state in state_map.items():
        progress[name] = state.get("last_index", 0)
    with open(PROGRESS_FILE, 'w') as f:
        json.dump(progress, f)

def download_image_robust(state, split, pest_name):
    """
    Tries to download the next available image from the generator.
    Updates state['last_index'] and state['processed'].
    Returns (Success: bool, ErrorMsg: str or None)
    """
    url_gen = state["generator"]
    processed_files = state["processed"]
    
    while True:
        try:
            url, gbif_id, index = next(url_gen)
            state["last_index"] = index + 1
        except StopIteration:
            return False, "Exhausted"

        url_hash = str(abs(hash(url)))[:8]
        ext = ".jpg"
        if ".png" in url.lower(): ext = ".png"
        elif ".webp" in url.lower(): ext = ".webp"
        
        filename = f"{gbif_id}_{url_hash}{ext}"
        
        if filename in processed_files:
            continue
            
        target_dir = DATASET_DIR / split / pest_name
        ensure_dir(target_dir)
        target_path = target_dir / filename

        try:
            headers = {'User-Agent': 'Mozilla/5.0'}
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=10) as response:
                content = response.read()
                with open(target_path, 'wb') as out_file:
                    out_file.write(content)
            processed_files.add(filename)
            return True, None
        except Exception as e:
            logging.warning(f"Failed URL {url}: {e}. Trying next...")
            continue

def main():
    logging.info("Starting Dataset Build (Resume Optimized)...")
    
    valid_classes = []
    if not STATS_CSV.exists():
        logging.error("Statistics file not found. Run check_url_stats.py first.")
        return

    with open(STATS_CSV, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if int(row['url_count']) >= MIN_URL_COUNT:
                valid_classes.append(row['pest_name'])

    logging.info(f"Selected {len(valid_classes)} classes.")
    
    saved_progress = load_progress()
    class_states = {}
    for name in valid_classes:
        last_idx = saved_progress.get(name, 0)
        class_states[name] = {
            "generator": get_url_generator(BASE_DIR / name, skip_until=last_idx),
            "last_index": last_idx,
            "counts": {
                "train": len(list((DATASET_DIR / "train" / name).glob("*"))) if (DATASET_DIR / "train" / name).exists() else 0,
                "val": len(list((DATASET_DIR / "val" / name).glob("*"))) if (DATASET_DIR / "val" / name).exists() else 0,
                "test": len(list((DATASET_DIR / "test" / name).glob("*"))) if (DATASET_DIR / "test" / name).exists() else 0,
            },
            "processed": get_processed_files(name),
            "finished": False
        }

    # Determine starting round based on minimum count among all classes
    start_round = 1
    if valid_classes:
        min_test = min(class_states[name]["counts"]["test"] for name in valid_classes)
        start_round = min_test + 1

    for round_num in range(start_round, 101):
        logging.info(f"=== Round {round_num}/100 ===")
        
        # 1. Test
        for name in valid_classes:
            state = class_states[name]
            if state["finished"]: continue
            if state["counts"]["test"] < TEST_TARGET and state["counts"]["test"] < round_num:
                success, err = download_image_robust(state, "test", name)
                if success:
                    state["counts"]["test"] += 1
                elif err == "Exhausted":
                    state["finished"] = True
            save_progress(class_states) # Frequent save

        # 2. Train (Batch of 10)
        for name in valid_classes:
            state = class_states[name]
            if state["finished"]: continue
            target_for_this_round = round_num * TRAIN_BATCH_SIZE
            for _ in range(TRAIN_BATCH_SIZE):
                if state["counts"]["train"] < TRAIN_TARGET and state["counts"]["train"] < target_for_this_round:
                    success, err = download_image_robust(state, "train", name)
                    if success:
                        state["counts"]["train"] += 1
                    elif err == "Exhausted":
                        state["finished"] = True
                        break
            logging.info(f"Progress {name}: Test={state['counts']['test']}, Train={state['counts']['train']}, Val={state['counts']['val']}")
            save_progress(class_states) # Frequent save

        # 3. Val
        for name in valid_classes:
            state = class_states[name]
            if state["finished"]: continue
            if state["counts"]["val"] < VAL_TARGET and state["counts"]["val"] < round_num:
                success, err = download_image_robust(state, "val", name)
                if success:
                    state["counts"]["val"] += 1
                elif err == "Exhausted":
                    state["finished"] = True
            save_progress(class_states) # Frequent save

    logging.info("Dataset build completed!")
    # Log final counts
    for name, state in class_states.items():
        logging.info(f"Final {name}: {state['counts']}")

if __name__ == "__main__":
    main()
