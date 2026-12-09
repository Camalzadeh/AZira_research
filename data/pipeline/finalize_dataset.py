import os
import csv
import logging
import json
import urllib.request
from pathlib import Path

# Configuration
BASE_DIR = Path(r"g:\My Drive\Pest Detection")
DATASET_DIR = BASE_DIR / "dataset"
LOG_DIR = DATASET_DIR / "logs"
STATS_CSV = BASE_DIR / "images" / "url_statistics.csv"
PROGRESS_FILE = LOG_DIR / "progress_state.json"
CLASSES_CSV = DATASET_DIR / "classes.csv"

# Targets
TRAIN_TARGET = 1000
VAL_TARGET = 100
TEST_TARGET = 100

def ensure_dir(path):
    try:
        if not path.exists():
            path.mkdir(parents=True, exist_ok=True)
    except:
        pass

# Setup Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_DIR / "finalize_build.log", encoding='utf-8'),
        logging.StreamHandler()
    ]
)

def get_url_generator(pest_folder_path, skip_until=0):
    multimedia_file = pest_folder_path / "multimedia.txt"
    if not multimedia_file.exists():
        return
    with open(multimedia_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for i, row in enumerate(reader):
            if i < skip_until: continue
            url = row.get('identifier')
            gbif_id = row.get('gbifID', 'unknown')
            if url and url.startswith('http'):
                yield (url, gbif_id, i)

def get_processed_files(pest_name):
    processed = set()
    for split in ["train", "val", "test"]:
        split_dir = DATASET_DIR / split / pest_name
        if split_dir.exists():
            for f in split_dir.iterdir():
                if f.is_file(): processed.add(f.name)
    return processed

def load_progress():
    if PROGRESS_FILE.exists():
        try:
            with open(PROGRESS_FILE, 'r') as f: return json.load(f)
        except: return {}
    return {}

def save_progress(state_map):
    progress = {name: state.get("last_index", 0) for name, state in state_map.items()}
    with open(PROGRESS_FILE, 'w') as f:
        json.dump(progress, f)

def download_image_robust(state, split, pest_name):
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
        
        if filename in processed_files: continue
            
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
    logging.info("Starting Dataset Finalization (Ensuring Targets)...")
    
    valid_classes = []
    if not STATS_CSV.exists():
        logging.error("Stats CSV not found.")
        return

    with open(STATS_CSV, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if int(row['url_count']) >= 1200: # We only care about main classes
                valid_classes.append(row['pest_name'])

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

    for name in valid_classes:
        state = class_states[name]
        logging.info(f"Finalizing {name}... Current: {state['counts']}")
        
        # Fill Test
        while state["counts"]["test"] < TEST_TARGET:
            success, err = download_image_robust(state, "test", name)
            if success: state["counts"]["test"] += 1
            elif err == "Exhausted": break
            save_progress(class_states)
            
        # Fill Val
        while state["counts"]["val"] < VAL_TARGET:
            success, err = download_image_robust(state, "val", name)
            if success: state["counts"]["val"] += 1
            elif err == "Exhausted": break
            save_progress(class_states)

        # Fill Train
        while state["counts"]["train"] < TRAIN_TARGET:
            success, err = download_image_robust(state, "train", name)
            if success: state["counts"]["train"] += 1
            elif err == "Exhausted": break
            save_progress(class_states)

        logging.info(f"Done {name}: {state['counts']}")

    # Create classes.csv summary
    logging.info(f"Creating {CLASSES_CSV}...")
    with open(CLASSES_CSV, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["pest_name", "train_count", "val_count", "test_count", "total"])
        for name in valid_classes:
            counts = class_states[name]["counts"]
            total = sum(counts.values())
            writer.writerow([name, counts['train'], counts['val'], counts['test'], total])

    logging.info("Finalization complete!")

if __name__ == "__main__":
    main()
