from __future__ import annotations
from pathlib import Path

def main():
    raw_dir = Path("data/raw/oisst")
    raw_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(raw_dir.glob("*.nc"))
    if not files:
        print("No OISST .nc files found in data/raw/oisst/")
        print("Download OISST daily NetCDF files and place them here.")
        return
    print(f"Found {len(files)} OISST files. Example: {files[0].name}")

if __name__ == "__main__":
    main()
