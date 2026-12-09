import os
import csv
from pathlib import Path

# Configuration
BASE_DIR = Path(r"g:\My Drive\Pest Detection")
OUTPUT_FILE_TXT = BASE_DIR / "images" / "url_statistics.txt"
OUTPUT_FILE_CSV = BASE_DIR / "images" / "url_statistics.csv"

try:
    from pest_priorities import PEST_PRIORITIES
except ImportError:
    PEST_PRIORITIES = {}

def count_urls_in_folder(pest_folder_path):
    multimedia_file = pest_folder_path / "multimedia.txt"
    if not multimedia_file.exists():
        return None
    
    count = 0
    try:
        with open(multimedia_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f, delimiter='\t')
            for row in reader:
                url = row.get('identifier')
                if url and url.startswith('http'):
                    count += 1
        return count
    except Exception as e:
        print(f"Error reading {multimedia_file}: {e}")
        return 0

def main():
    print("Recalculating URL statistics based on PEST_PRIORITIES map...")
    
    # Collect current stats
    stats = []
    total_all = 0
    
    folders = [d for d in BASE_DIR.iterdir() if d.is_dir() and d.name != "images" and d.name != "dataset" and not d.name.startswith(".")]
    
    for folder in folders:
        count = count_urls_in_folder(folder)
        if count is not None:
            priority = PEST_PRIORITIES.get(folder.name, None)
            stats.append({
                "name": folder.name,
                "count": count,
                "priority": priority
            })
            total_all += count

    # Sort by priority (1 is highest, None last)
    def sort_key(x):
        p = x["priority"]
        if p is not None:
            return (0, p)
        return (1, x["name"])
    
    stats.sort(key=sort_key)

    # 1. Write TXT
    with open(OUTPUT_FILE_TXT, 'w', encoding='utf-8') as f:
        f.write(f"{'Pest Name':<40} | {'Total URLs':<10} | {'Priority':<8}\n")
        f.write("-" * 65 + "\n")
        for item in stats:
            prio = item['priority'] if item['priority'] is not None else ""
            f.write(f"{item['name']:<40} | {item['count']:<10} | {prio:<8}\n")
        f.write("-" * 65 + "\n")
        f.write(f"{'TOTAL':<40} | {total_all:<10}\n")

    # 2. Write CSV
    with open(OUTPUT_FILE_CSV, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=["pest_name", "url_count", "priority"])
        writer.writeheader()
        for item in stats:
            writer.writerow({
                "pest_name": item["name"],
                "url_count": item["count"],
                "priority": item["priority"] if item["priority"] is not None else ""
            })

    print(f"\nStatistics saved to:")
    print(f"  - TXT: {OUTPUT_FILE_TXT}")
    print(f"  - CSV: {OUTPUT_FILE_CSV}")
    print(f"Grand Total URLs: {total_all}")

if __name__ == "__main__":
    main()
