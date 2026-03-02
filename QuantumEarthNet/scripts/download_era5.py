from __future__ import annotations
from pathlib import Path
import cdsapi

def main():
    raw_dir = Path("data/raw/era5")
    raw_dir.mkdir(parents=True, exist_ok=True)
    c = cdsapi.Client()
    years = [str(y) for y in range(2000, 2021)]
    variables = [
        "2m_temperature",
        "10m_u_component_of_wind",
        "10m_v_component_of_wind",
        "total_precipitation",
    ]
    months = [f"{m:02d}" for m in range(1, 13)]
    days = [f"{d:02d}" for d in range(1, 32)]
    hours = [f"{h:02d}:00" for h in range(0, 24)]
    for year in years:
        for month in months:
            target = raw_dir / f"era5_single_{year}_{month}.nc"
            if target.exists():
                print(f"Skip existing: {target}")
                continue
            print(f"Downloading ERA5 {year}-{month} -> {target}")
            c.retrieve(
                "reanalysis-era5-single-levels",
                {
                    "product_type": "reanalysis",
                    "format": "netcdf",
                    "variable": variables,
                    "year": year,
                    "month": month,
                    "day": days,
                    "time": hours,
                },
                str(target),
            )

if __name__ == "__main__":
    main()
