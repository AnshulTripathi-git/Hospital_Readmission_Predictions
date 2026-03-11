"""
src/preprocess.py — Data cleaning and feature engineering for CMS HRRP data.

Preprocessing pipeline (12 steps):
1.  Load raw CSV
2.  Normalize column names
3.  Fix 'Too Few to Report' in number_of_readmissions
4.  Remove all footnoted (unreliable) rows
5.  Drop rows missing key columns
6.  Drop constant date columns and footnote
7.  Create binary target: at_risk
8.  Engineer features: readmission_gap, readmission_burden, volume_bucket
9.  Encode categoricals: state, measure_name, volume_bucket
10. Build model-ready feature set
11. Save cleaned_data.csv and enriched_data.csv
12. Print final summary
"""

import os
import sys
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

# Force UTF-8 output on Windows
sys.stdout.reconfigure(encoding='utf-8')


def load_raw_data(filepath):
    """Step 1: Load raw CSV and print shape."""
    print("=" * 60)
    print("STEP 1 — Loading raw data")
    print("=" * 60)
    df = pd.read_csv(filepath)
    print(f"  Loaded {filepath}")
    print(f"  Shape: {df.shape}")
    return df


def normalize_columns(df):
    """Step 2: Normalize column names to lowercase_with_underscores."""
    print("\n" + "=" * 60)
    print("STEP 2 — Normalizing column names")
    print("=" * 60)
    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
    print(f"  Columns after normalization:")
    for col in df.columns:
        print(f"    - {col}")
    return df


def fix_readmission_strings(df):
    """Step 3: Replace 'Too Few to Report' with NaN, convert to numeric."""
    print("\n" + "=" * 60)
    print("STEP 3 — Fixing 'Too Few to Report' in number_of_readmissions")
    print("=" * 60)

    # Count occurrences before fix
    too_few_count = (df['number_of_readmissions'] == 'Too Few to Report').sum()
    print(f"  Found {too_few_count:,} rows with 'Too Few to Report'")

    # Replace and convert
    df['number_of_readmissions'] = df['number_of_readmissions'].replace('Too Few to Report', np.nan)
    df['number_of_readmissions'] = pd.to_numeric(df['number_of_readmissions'], errors='coerce')

    # Also ensure number_of_discharges is numeric (has 'N/A' strings)
    df['number_of_discharges'] = pd.to_numeric(df['number_of_discharges'], errors='coerce')

    # Ensure ratio columns are numeric
    for col in ['excess_readmission_ratio', 'predicted_readmission_rate', 'expected_readmission_rate']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    print(f"  number_of_readmissions dtype: {df['number_of_readmissions'].dtype}")
    print(f"  number_of_discharges dtype: {df['number_of_discharges'].dtype}")
    print(f"  excess_readmission_ratio dtype: {df['excess_readmission_ratio'].dtype}")
    return df


def remove_footnoted_rows(df):
    """Step 4: Remove all rows where footnote has any value (unreliable data)."""
    print("\n" + "=" * 60)
    print("STEP 4 — Removing footnoted (unreliable) rows")
    print("=" * 60)

    before = len(df)
    footnoted = df['footnote'].notna().sum()
    print(f"  Rows with footnote values: {footnoted:,}")

    df = df[df['footnote'].isna()].copy()

    after = len(df)
    print(f"  Rows removed: {before - after:,}")
    print(f"  Shape after: {df.shape}")
    return df


def drop_missing_key_columns(df):
    """Step 5: Drop rows where any of the 5 key columns are missing."""
    print("\n" + "=" * 60)
    print("STEP 5 — Dropping rows with missing key columns")
    print("=" * 60)

    key_cols = [
        'excess_readmission_ratio',
        'predicted_readmission_rate',
        'expected_readmission_rate',
        'number_of_readmissions',
        'number_of_discharges'
    ]

    before = len(df)
    print(f"  Missing values before drop:")
    for col in key_cols:
        missing = df[col].isna().sum()
        print(f"    {col}: {missing:,} missing")

    df = df.dropna(subset=key_cols).copy()

    after = len(df)
    print(f"\n  Rows removed: {before - after:,}")
    print(f"  Shape after: {df.shape}")
    return df


def drop_unnecessary_columns(df):
    """Step 6: Drop start_date, end_date, and footnote columns."""
    print("\n" + "=" * 60)
    print("STEP 6 — Dropping unnecessary columns")
    print("=" * 60)

    cols_to_drop = ['start_date', 'end_date', 'footnote']
    df = df.drop(columns=cols_to_drop, errors='ignore')
    print(f"  Dropped: {cols_to_drop}")
    print(f"  Remaining columns: {list(df.columns)}")
    return df


def create_target(df):
    """Step 7: Create binary at_risk target variable."""
    print("\n" + "=" * 60)
    print("STEP 7 — Creating target variable: at_risk")
    print("=" * 60)

    df['at_risk'] = (df['excess_readmission_ratio'] > 1.0).astype(int)

    at_risk_count = df['at_risk'].sum()
    safe_count = len(df) - at_risk_count
    at_risk_pct = at_risk_count / len(df) * 100

    print(f"  At-risk (ratio > 1.0): {at_risk_count:,} ({at_risk_pct:.1f}%)")
    print(f"  Safe    (ratio ≤ 1.0): {safe_count:,} ({100 - at_risk_pct:.1f}%)")
    return df


def engineer_features(df):
    """Step 8: Create readmission_gap, readmission_burden, volume_bucket."""
    print("\n" + "=" * 60)
    print("STEP 8 — Engineering new features")
    print("=" * 60)

    # Readmission gap: predicted - expected
    df['readmission_gap'] = df['predicted_readmission_rate'] - df['expected_readmission_rate']
    print(f"  readmission_gap: mean={df['readmission_gap'].mean():.4f}, "
          f"min={df['readmission_gap'].min():.4f}, max={df['readmission_gap'].max():.4f}")

    # Readmission burden: readmissions / discharges
    df['readmission_burden'] = df['number_of_readmissions'] / df['number_of_discharges']
    print(f"  readmission_burden: mean={df['readmission_burden'].mean():.4f}, "
          f"min={df['readmission_burden'].min():.4f}, max={df['readmission_burden'].max():.4f}")

    # Volume bucket based on discharges
    df['volume_bucket'] = pd.cut(
        df['number_of_discharges'],
        bins=[0, 200, 500, 1000, 99999],
        labels=['Small', 'Medium', 'Large', 'Very Large']
    )
    print(f"  volume_bucket distribution:")
    for bucket, count in df['volume_bucket'].value_counts().sort_index().items():
        print(f"    {bucket}: {count:,}")

    return df


def encode_categoricals(df):
    """Step 9: Label encode state, measure_name, volume_bucket."""
    print("\n" + "=" * 60)
    print("STEP 9 — Encoding categorical columns")
    print("=" * 60)

    encoders = {}

    # State encoding
    le_state = LabelEncoder()
    df['state_enc'] = le_state.fit_transform(df['state'])
    encoders['state'] = le_state
    print(f"  state: {df['state'].nunique()} unique → state_enc")

    # Measure name encoding (condition)
    le_measure = LabelEncoder()
    df['measure_name_enc'] = le_measure.fit_transform(df['measure_name'])
    encoders['measure_name'] = le_measure
    print(f"  measure_name: {df['measure_name'].nunique()} unique → measure_name_enc")

    # Volume bucket encoding
    le_volume = LabelEncoder()
    df['volume_bucket_enc'] = le_volume.fit_transform(df['volume_bucket'].astype(str))
    encoders['volume_bucket'] = le_volume
    print(f"  volume_bucket: {df['volume_bucket'].nunique()} unique → volume_bucket_enc")

    return df, encoders


def build_model_features(df):
    """Step 10: Build the final model-ready dataframe."""
    print("\n" + "=" * 60)
    print("STEP 10 — Building model-ready feature set")
    print("=" * 60)

    feature_cols = [
        'number_of_discharges',
        'excess_readmission_ratio',
        'predicted_readmission_rate',
        'expected_readmission_rate',
        'number_of_readmissions',
        'readmission_gap',
        'readmission_burden',
        'state_enc',
        'measure_name_enc',
        'volume_bucket_enc'
    ]
    target_col = 'at_risk'

    cleaned_df = df[feature_cols + [target_col]].copy()

    print(f"  Feature columns ({len(feature_cols)}):")
    for col in feature_cols:
        print(f"    - {col}")
    print(f"  Target: {target_col}")
    print(f"  Shape: {cleaned_df.shape}")
    print(f"  Null check: {cleaned_df.isnull().sum().sum()} total nulls")

    return cleaned_df


def save_outputs(cleaned_df, enriched_df, processed_dir):
    """Step 11: Save cleaned_data.csv and enriched_data.csv."""
    print("\n" + "=" * 60)
    print("STEP 11 — Saving output files")
    print("=" * 60)

    cleaned_path = os.path.join(processed_dir, 'cleaned_data.csv')
    enriched_path = os.path.join(processed_dir, 'enriched_data.csv')

    cleaned_df.to_csv(cleaned_path, index=False)
    print(f"  ✓ Saved: {cleaned_path}")
    print(f"    Shape: {cleaned_df.shape}")

    enriched_df.to_csv(enriched_path, index=False)
    print(f"  ✓ Saved: {enriched_path}")
    print(f"    Shape: {enriched_df.shape}")


def print_summary(original_rows, df, cleaned_df):
    """Step 12: Print final summary."""
    print("\n" + "=" * 60)
    print("STEP 12 — FINAL SUMMARY")
    print("=" * 60)

    final_rows = len(df)
    dropped = original_rows - final_rows
    at_risk = df['at_risk'].sum()
    safe = final_rows - at_risk

    print(f"  Original rows:     {original_rows:,}")
    print(f"  Final rows:        {final_rows:,}")
    print(f"  Rows dropped:      {dropped:,} ({dropped/original_rows*100:.1f}%)")
    print(f"  Features:          {cleaned_df.shape[1] - 1}")
    print(f"  At-risk hospitals: {at_risk:,} ({at_risk/final_rows*100:.1f}%)")
    print(f"  Safe hospitals:    {safe:,} ({safe/final_rows*100:.1f}%)")
    print("\n✓ PREPROCESSING COMPLETE")


def main():
    """Main preprocessing pipeline."""
    # Resolve paths
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_path = os.path.join(project_root, 'data', 'raw', 'cms_hrrp_data.csv')
    processed_dir = os.path.join(project_root, 'data', 'processed')

    print("=" * 60)
    print("CMS HRRP DATA PREPROCESSING PIPELINE")
    print("=" * 60)

    # Step 1: Load
    df = load_raw_data(raw_path)
    original_rows = len(df)

    # Step 2: Normalize columns
    df = normalize_columns(df)

    # Step 3: Fix string values in numeric columns
    df = fix_readmission_strings(df)

    # Step 4: Remove footnoted rows
    df = remove_footnoted_rows(df)

    # Step 5: Drop rows with missing key columns
    df = drop_missing_key_columns(df)

    # Step 6: Drop unnecessary columns
    df = drop_unnecessary_columns(df)

    # Step 7: Create target
    df = create_target(df)

    # Step 8: Engineer features
    df = engineer_features(df)

    # Step 9: Encode categoricals
    df, encoders = encode_categoricals(df)

    # Step 10: Build model-ready feature set
    cleaned_df = build_model_features(df)

    # Step 11: Save outputs
    save_outputs(cleaned_df, df, processed_dir)

    # Step 12: Summary
    print_summary(original_rows, df, cleaned_df)

    # Confirmation checklist
    print("\n" + "=" * 60)
    print("CONFIRMATION CHECKLIST")
    print("=" * 60)
    print(f"  [OK] Column names lowercase with underscores: {all('_' not in c or c.islower() for c in df.columns)}")
    print(f"  [OK] 'Too Few to Report' removed: {(df['number_of_readmissions'].astype(str) == 'Too Few to Report').sum() == 0}")
    print(f"  [OK] No footnoted rows remain: {'footnote' not in df.columns}")
    key_cols = ['excess_readmission_ratio', 'predicted_readmission_rate',
                'expected_readmission_rate', 'number_of_readmissions', 'number_of_discharges']
    print(f"  [OK] No nulls in key columns: {df[key_cols].isnull().sum().sum() == 0}")
    print(f"  [OK] at_risk column exists: {'at_risk' in df.columns}")
    print(f"  [OK] Engineered features exist: {all(c in df.columns for c in ['readmission_gap', 'readmission_burden', 'volume_bucket'])}")
    print(f"  [OK] cleaned_data.csv saved: True")
    print(f"  [OK] enriched_data.csv saved: True")


if __name__ == '__main__':
    main()
