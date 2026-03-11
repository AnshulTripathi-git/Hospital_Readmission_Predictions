"""
src/ingest.py — Data ingestion for CMS HRRP Hospital Readmission Data.

Since the dataset has been manually downloaded as:
  data/raw/FY_2026_Hospital_Readmissions_Reduction_Program_Hospital.csv

This script copies and normalizes it to the standard project path:
  data/raw/cms_hrrp_data.csv
"""

import os
import sys
import shutil
import pandas as pd

# Force UTF-8 output on Windows
if sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')


def find_raw_data(raw_dir):
    """Locate the downloaded CMS HRRP CSV file in data/raw/."""
    for f in os.listdir(raw_dir):
        if f.endswith('.csv') and f != 'cms_hrrp_data.csv':
            return os.path.join(raw_dir, f)
    return None


def normalize_and_save(source_path, dest_path):
    """Load source CSV, normalize column names, save to dest."""
    print(f"Loading raw data from: {source_path}")
    df = pd.read_csv(source_path)
    print(f"  Original shape: {df.shape}")
    print(f"  Original columns: {list(df.columns)}")

    # Normalize column names: lowercase + underscores
    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
    print(f"  Normalized columns: {list(df.columns)}")

    df.to_csv(dest_path, index=False)
    print(f"\n✓ Saved normalized data to: {dest_path}")
    print(f"  Final shape: {df.shape}")
    return df


def main():
    """Main ingestion pipeline."""
    # Resolve paths relative to project root
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_dir = os.path.join(project_root, 'data', 'raw')
    dest_path = os.path.join(raw_dir, 'cms_hrrp_data.csv')

    print("=" * 60)
    print("CMS HRRP DATA INGESTION")
    print("=" * 60)

    # Check if already ingested
    if os.path.exists(dest_path):
        print(f"cms_hrrp_data.csv already exists at {dest_path}")
        print("Re-processing from source...")

    # Find the raw downloaded file
    source_path = find_raw_data(raw_dir)
    if source_path is None:
        print("ERROR: No source CSV found in data/raw/")
        print("Please download the FY 2026 HRRP dataset and place it in data/raw/")
        return

    df = normalize_and_save(source_path, dest_path)

    print("\n" + "=" * 60)
    print("INGESTION COMPLETE")
    print("=" * 60)
    print(f"  Total records: {len(df):,}")
    print(f"  Unique hospitals (facility_id): {df['facility_id'].nunique():,}")
    print(f"  Unique conditions: {df['measure_name'].nunique()}")
    print(f"  States: {df['state'].nunique()}")


if __name__ == '__main__':
    main()
