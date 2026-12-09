import os
import shutil
from pathlib import Path

BASE_DIR = Path(r"g:\My Drive\Pest Detection")

def fix_pest_folder(pest_path):
    # Check if multimedia.txt already exists at root
    if (pest_path / "multimedia.txt").exists():
        print(f"Skipping {pest_path.name}: multimedia.txt already at root.")
        return

    # Look for a subdirectory that contains multimedia.txt
    subdirs = [d for d in pest_path.iterdir() if d.is_dir()]
    
    for subdir in subdirs:
        if (subdir / "multimedia.txt").exists():
            print(f"Fixing {pest_path.name}: Moving content from {subdir.name} to root.")
            
            # Move all items from subdir to root
            for item in subdir.iterdir():
                target = pest_path / item.name
                if target.exists():
                    if item.is_dir():
                        # If it's a dir, maybe it's 'dataset'. We can merge or skip.
                        # For GBIF, 'dataset' is common.
                        try:
                            shutil.copytree(item, target, dirs_exist_ok=True)
                            shutil.rmtree(item)
                        except Exception as e:
                            print(f"  Error moving directory {item.name}: {e}")
                    else:
                        # If it's a file like desktop.ini, maybe skip or overwrite
                        try:
                            shutil.move(str(item), str(target))
                        except Exception as e:
                            print(f"  Error moving file {item.name}: {e}")
                else:
                    shutil.move(str(item), str(target))
            
            # Remove the now empty subdir
            try:
                subdir.rmdir()
                print(f"  Deleted empty folder {subdir.name}")
            except Exception as e:
                print(f"  Could not delete {subdir.name}: {e}")
            
            return # Assuming only one such folder

def main():
    print("Starting folder structure fix...")
    for item in BASE_DIR.iterdir():
        if item.is_dir() and item.name != "images" and not item.name.startswith("."):
            fix_pest_folder(item)
    print("Finished.")

if __name__ == "__main__":
    main()
