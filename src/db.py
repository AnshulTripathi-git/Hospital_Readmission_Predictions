"""
src/db.py — SQLite database creation and query execution for CMS HRRP data.

Creates a normalized database with 3 tables:
  - hospitals: facility_id (PK), facility_name, state
  - readmission_stats: per-hospital, per-condition metrics
  - model_predictions: ML model predictions

Loads data from processed CSVs and runs analysis queries.
"""

import os
import sys
import sqlite3
import pandas as pd
from datetime import datetime

# Force UTF-8 output on Windows
sys.stdout.reconfigure(encoding='utf-8')


def create_schema(conn, schema_path):
    """Create database tables from schema.sql."""
    print("Creating database schema...")
    with open(schema_path, 'r') as f:
        schema_sql = f.read()
    conn.executescript(schema_sql)
    print("  ✓ Schema created successfully")


def load_hospitals(conn, enriched_df):
    """Load unique hospitals into the hospitals table."""
    print("\nLoading hospitals table...")
    hospitals = enriched_df[['facility_id', 'facility_name', 'state']].drop_duplicates(subset='facility_id')
    hospitals.to_sql('hospitals', conn, if_exists='replace', index=False)
    print(f"  ✓ Loaded {len(hospitals):,} hospitals")


def load_readmission_stats(conn, enriched_df):
    """Load readmission statistics into the readmission_stats table."""
    print("\nLoading readmission_stats table...")
    stats_cols = [
        'facility_id', 'measure_name',
        'number_of_discharges', 'number_of_readmissions',
        'excess_readmission_ratio', 'predicted_readmission_rate',
        'expected_readmission_rate', 'readmission_gap',
        'readmission_burden', 'at_risk'
    ]
    stats_df = enriched_df[stats_cols].copy()
    stats_df.to_sql('readmission_stats', conn, if_exists='replace', index=False)
    print(f"  ✓ Loaded {len(stats_df):,} readmission records")


def load_predictions(conn, predictions_path):
    """Load model predictions into the model_predictions table."""
    print("\nLoading model_predictions table...")
    if not os.path.exists(predictions_path):
        print("  ⚠ predictions.csv not found — skipping (run model.py first)")
        return

    pred_df = pd.read_csv(predictions_path)
    pred_df['predicted_at'] = datetime.now().isoformat()
    pred_df.to_sql('model_predictions', conn, if_exists='replace', index=False)
    print(f"  ✓ Loaded {len(pred_df):,} predictions")


def run_queries(conn, queries_path):
    """Run and print results for the 4 analysis queries."""
    print("\n" + "=" * 60)
    print("RUNNING ANALYSIS QUERIES")
    print("=" * 60)

    with open(queries_path, 'r') as f:
        queries_sql = f.read()

    # Parse individual queries (separated by comments)
    queries = []
    current_name = ""
    current_sql = ""

    for line in queries_sql.split('\n'):
        if line.strip().startswith('-- Q'):
            if current_sql.strip():
                queries.append((current_name, current_sql.strip()))
            current_name = line.strip().lstrip('- ')
            current_sql = ""
        elif not line.strip().startswith('--'):
            current_sql += line + "\n"

    if current_sql.strip():
        queries.append((current_name, current_sql.strip()))

    for name, sql in queries:
        if not sql:
            continue
        print(f"\n{'─' * 50}")
        print(f"  {name}")
        print(f"{'─' * 50}")
        try:
            result = pd.read_sql_query(sql, conn)
            print(result.to_string(index=False))
        except Exception as e:
            print(f"  Error: {e}")


def main():
    """Main database pipeline."""
    # Resolve paths
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    db_path = os.path.join(project_root, 'outputs', 'readmission.db')
    schema_path = os.path.join(project_root, 'sql', 'schema.sql')
    queries_path = os.path.join(project_root, 'sql', 'queries.sql')
    enriched_path = os.path.join(project_root, 'data', 'processed', 'enriched_data.csv')
    predictions_path = os.path.join(project_root, 'outputs', 'predictions.csv')

    print("=" * 60)
    print("BUILDING SQLITE DATABASE")
    print("=" * 60)

    # Remove old database if exists
    if os.path.exists(db_path):
        os.remove(db_path)
        print(f"  Removed old database: {db_path}")

    # Load enriched data
    print(f"\nLoading enriched data from: {enriched_path}")
    enriched_df = pd.read_csv(enriched_path)
    print(f"  Shape: {enriched_df.shape}")

    # Connect and build
    conn = sqlite3.connect(db_path)

    try:
        create_schema(conn, schema_path)
        load_hospitals(conn, enriched_df)
        load_readmission_stats(conn, enriched_df)
        load_predictions(conn, predictions_path)
        conn.commit()

        print(f"\n✓ Database saved to: {db_path}")

        # Run analysis queries
        run_queries(conn, queries_path)

    finally:
        conn.close()

    print("\n" + "=" * 60)
    print("DATABASE BUILD COMPLETE")
    print("=" * 60)


if __name__ == '__main__':
    main()
