"""
notebooks/01_eda.py — Exploratory Data Analysis for CMS HRRP Data.

Generates a 6-panel EDA dashboard saved as outputs/eda_dashboard.png:
  1. Bar chart: At-risk vs Not At-risk count with % labels
  2. Histogram: Excess readmission ratio distribution with threshold line
  3. Horizontal bar: At-risk rate % by condition (measure_name)
  4. Bar chart: At-risk rate % by volume bucket
  5. Box plot: Readmission burden by volume bucket
  6. Bar chart: Top 10 states by at-risk rate %
"""

import os
import sys
import pandas as pd

# Force UTF-8 output on Windows
if sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')


def load_data():
    """Load the enriched dataset."""
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(project_root, 'data', 'processed', 'enriched_data.csv')
    df = pd.read_csv(path)
    print(f"Loaded enriched data: {df.shape}")
    return df, project_root


def short_condition_label(measure_name):
    """Convert READM-30-XXX-HRRP codes to readable short labels."""
    mapping = {
        'READM-30-AMI-HRRP': 'Heart Attack\n(AMI)',
        'READM-30-CABG-HRRP': 'Heart Bypass\n(CABG)',
        'READM-30-COPD-HRRP': 'Lung Disease\n(COPD)',
        'READM-30-HF-HRRP': 'Heart Failure\n(HF)',
        'READM-30-HIP-KNEE-HRRP': 'Hip/Knee\nReplacement',
        'READM-30-PN-HRRP': 'Pneumonia\n(PN)'
    }
    return mapping.get(measure_name, measure_name)


def create_dashboard(df, project_root):
    """Generate the 6-panel EDA dashboard."""
    # Setup
    sns.set_style('whitegrid')
    palette = sns.color_palette('coolwarm', 10)
    fig, axes = plt.subplots(2, 3, figsize=(18, 14))
    fig.suptitle('Hospital Readmission Risk - Exploratory Data Analysis\n(CMS HRRP FY 2026 Data)',
                 fontsize=18, fontweight='bold', y=1.02)

    # ─────────────────────────────────────────────────────────
    # Panel 1: At-risk vs Not At-risk count
    # ─────────────────────────────────────────────────────────
    ax = axes[0, 0]
    counts = df['at_risk'].value_counts().sort_index()
    labels = ['Safe (<=1.0)', 'At-Risk (>1.0)']
    colors = [palette[1], palette[-2]]
    bars = ax.bar(labels, counts.values, color=colors, edgecolor='white', linewidth=1.5)

    total = counts.sum()
    for bar, val in zip(bars, counts.values):
        pct = val / total * 100
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 30,
                f'{val:,}\n({pct:.1f}%)', ha='center', va='bottom',
                fontsize=11, fontweight='bold')

    ax.set_title('At-Risk vs Safe Hospitals', fontsize=14, fontweight='bold')
    ax.set_ylabel('Number of Records', fontsize=11)
    ax.set_ylim(0, counts.max() * 1.2)

    # ─────────────────────────────────────────────────────────
    # Panel 2: Excess Readmission Ratio distribution
    # ─────────────────────────────────────────────────────────
    ax = axes[0, 1]
    sns.histplot(df['excess_readmission_ratio'], bins=50, color=palette[4],
                 edgecolor='white', alpha=0.85, ax=ax)
    ax.axvline(x=1.0, color='red', linestyle='--', linewidth=2.5, label='National Avg (1.0)')
    ax.legend(fontsize=10, loc='upper right')
    ax.set_title('Excess Readmission Ratio Distribution', fontsize=14, fontweight='bold')
    ax.set_xlabel('Excess Readmission Ratio', fontsize=11)
    ax.set_ylabel('Frequency', fontsize=11)

    # ─────────────────────────────────────────────────────────
    # Panel 3: At-risk rate by condition (horizontal bar)
    # ─────────────────────────────────────────────────────────
    ax = axes[0, 2]
    cond_risk = df.groupby('measure_name')['at_risk'].mean().sort_values() * 100
    cond_labels = [short_condition_label(c) for c in cond_risk.index]
    colors_cond = sns.color_palette('coolwarm', len(cond_risk))

    bars = ax.barh(cond_labels, cond_risk.values, color=colors_cond, edgecolor='white', linewidth=1)
    for bar, val in zip(bars, cond_risk.values):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f'{val:.1f}%', ha='left', va='center', fontsize=10, fontweight='bold')

    ax.set_title('At-Risk Rate % by Condition', fontsize=14, fontweight='bold')
    ax.set_xlabel('At-Risk Rate (%)', fontsize=11)
    ax.set_xlim(0, cond_risk.max() * 1.15)

    # ─────────────────────────────────────────────────────────
    # Panel 4: At-risk rate by volume bucket
    # ─────────────────────────────────────────────────────────
    ax = axes[1, 0]
    bucket_order = ['Small', 'Medium', 'Large', 'Very Large']
    vol_risk = df.groupby('volume_bucket', observed=False)['at_risk'].mean().reindex(bucket_order) * 100
    colors_vol = sns.color_palette('coolwarm', len(vol_risk))

    bars = ax.bar(vol_risk.index, vol_risk.values, color=colors_vol, edgecolor='white', linewidth=1.5)
    for bar, val in zip(bars, vol_risk.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')

    ax.set_title('At-Risk Rate % by Hospital Volume', fontsize=14, fontweight='bold')
    ax.set_ylabel('At-Risk Rate (%)', fontsize=11)
    ax.set_ylim(0, vol_risk.max() * 1.15)

    # ─────────────────────────────────────────────────────────
    # Panel 5: Readmission burden by volume bucket (box plot)
    # ─────────────────────────────────────────────────────────
    ax = axes[1, 1]
    sns.boxplot(x='volume_bucket', y='readmission_burden', data=df,
                order=bucket_order, palette='coolwarm', ax=ax,
                fliersize=3, linewidth=1.2)
    ax.set_title('Readmission Burden by Volume Bucket', fontsize=14, fontweight='bold')
    ax.set_xlabel('Volume Bucket', fontsize=11)
    ax.set_ylabel('Readmission Burden\n(readmissions / discharges)', fontsize=11)

    # ─────────────────────────────────────────────────────────
    # Panel 6: Top 10 states by at-risk rate
    # ─────────────────────────────────────────────────────────
    ax = axes[1, 2]
    # Only include states with at least 20 records for reliability
    state_counts = df.groupby('state').size()
    valid_states = state_counts[state_counts >= 20].index
    df_valid = df[df['state'].isin(valid_states)]

    state_risk = df_valid.groupby('state')['at_risk'].mean().sort_values(ascending=False).head(10) * 100
    colors_state = sns.color_palette('coolwarm_r', len(state_risk))

    bars = ax.bar(state_risk.index, state_risk.values, color=colors_state, edgecolor='white', linewidth=1)
    for bar, val in zip(bars, state_risk.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax.set_title('Top 10 States by At-Risk Rate %', fontsize=14, fontweight='bold')
    ax.set_ylabel('At-Risk Rate (%)', fontsize=11)
    ax.set_xlabel('State', fontsize=11)
    ax.set_ylim(0, state_risk.max() * 1.12)
    ax.tick_params(axis='x', rotation=0)

    # ─────────────────────────────────────────────────────────
    # Save
    # ─────────────────────────────────────────────────────────
    plt.tight_layout()
    output_path = os.path.join(project_root, 'outputs', 'eda_dashboard.png')
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"\n[OK] EDA dashboard saved to: {output_path}")
    return output_path


def print_key_stats(df):
    """Print key EDA statistics."""
    print("\n" + "=" * 60)
    print("KEY EDA STATISTICS")
    print("=" * 60)

    # Overall
    total = len(df)
    at_risk = df['at_risk'].sum()
    print(f"  Total records: {total:,}")
    print(f"  At-risk: {at_risk:,} ({at_risk/total*100:.1f}%)")
    print(f"  Unique hospitals: {df['facility_id'].nunique():,}")
    print(f"  States: {df['state'].nunique()}")

    # By condition
    print(f"\n  At-risk rate by condition:")
    cond_risk = df.groupby('measure_name')['at_risk'].mean().sort_values(ascending=False) * 100
    for cond, rate in cond_risk.items():
        label = short_condition_label(cond).replace('\n', ' ')
        print(f"    {label:25s} {rate:.1f}%")

    # By volume
    print(f"\n  At-risk rate by volume bucket:")
    vol_risk = df.groupby('volume_bucket', observed=False)['at_risk'].mean() * 100
    for bucket in ['Small', 'Medium', 'Large', 'Very Large']:
        if bucket in vol_risk.index:
            print(f"    {bucket:15s} {vol_risk[bucket]:.1f}%")

    # Excess readmission ratio stats
    err = df['excess_readmission_ratio']
    print(f"\n  Excess readmission ratio:")
    print(f"    Mean:   {err.mean():.4f}")
    print(f"    Median: {err.median():.4f}")
    print(f"    Std:    {err.std():.4f}")
    print(f"    Min:    {err.min():.4f}")
    print(f"    Max:    {err.max():.4f}")


def main():
    """Main EDA pipeline."""
    print("=" * 60)
    print("EXPLORATORY DATA ANALYSIS - CMS HRRP DATA")
    print("=" * 60)

    df, project_root = load_data()
    print_key_stats(df)
    output_path = create_dashboard(df, project_root)

    print("\n" + "=" * 60)
    print("EDA COMPLETE")
    print("=" * 60)


if __name__ == '__main__':
    main()
