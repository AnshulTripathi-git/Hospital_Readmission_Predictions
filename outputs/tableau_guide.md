# Tableau Dashboard Implementation Guide

This guide explains how to build a comprehensive Hospital Readmission dashboard in Tableau using the data generated from our machine learning pipeline.

## 1. Data Connection

1. Open Tableau Desktop.
2. Select **Connect to Data** -> **Text file**.
3. Import the following two files from the `outputs/` folder:
   - `predictions.csv` (contains all features, actual risk status, model predictions, and risk levels)
   - `../data/processed/enriched_data.csv` (if you want the full raw metrics before ML processing)
4. *Alternatively*, if your Tableau version supports it, you can connect directly to the SQLite database `outputs/readmission.db` using an ODBC driver.

## 2. Dashboard 1: Executive Overview (The "30,000 Foot View")

**Goal:** Show the current landscape of readmission risk across the country.

*   **KPI Cards (Top):**
    *   Total Hospitals Analyzed (Count of `facility_id`)
    *   Overall At-Risk Rate (% of total where `actual` = 1)
    *   Average Excess Readmission Ratio
*   **Map Visualization (Center):**
    *   **Geographic Role:** Double-click the `state` column (from `enriched_data.csv` joined on `facility_id` if missing in predictions, or use geographic mapping if state abbr is available).
    *   **Color:** Average `predicted` or % `actual` At-Risk. (Red for high risk, Green for low risk).
*   **Bar Chart (Bottom):**
    *   **Columns:** `measure_name` (Condition, e.g., Heart Failure, Pneumonia).
    *   **Rows:** Average `predicted` (At-Risk Rate).
    *   **Sort:** Descending to show the highest-risk conditions first.

## 3. Dashboard 2: Machine Learning Insights (Model Performance & Risk)

**Goal:** Visualize the XGBoost model's predictions and feature impacts.

*   **Risk Level Distribution (Pie Chart or Donut Chart):**
    *   **Dimension:** `risk_level` (High, Medium, Low).
    *   **Measure:** Count of Records.
    *   **Color:** High = Red, Medium = Orange/Yellow, Low = Green.
*   **Feature Scatter Plot (Identify Risk Drivers):**
    *   **Columns:** `readmission_burden` (or `number_of_readmissions`).
    *   **Rows:** `risk_score` (from 0.0 to 1.0).
    *   **Color:** `risk_level`.
    *   *Insight:* Shows how the raw volume of readmissions correlates to the model's assigned risk probability score.
*   **Confusion Matrix (Text Table with Heatmap):**
    *   **Columns:** `predicted` (0 or 1).
    *   **Rows:** `actual` (0 or 1).
    *   **Color:** Count of Records.
    *   *Insight:* Visually displays False Positives and False Negatives.

## 4. Dashboard 3: Hospital Deep-Dive (Operational view)

**Goal:** Allow administrators to drill down into specific facilities.

*   **Filters:** State, Measure Name (Condition), Volume Bucket.
*   **Detailed Crosstab (Table):**
    *   **Rows:** `facility_name`, `facility_id`, `state`.
    *   **Columns:** `number_of_discharges`, `number_of_readmissions`, `expected_readmission_rate`, `predicted_readmission_rate`, `risk_score`, `risk_level`.
    *   **Highlighting:** Add a conditional color format to the `risk_level` column to immediately flag High-Risk hospitals in the table for intervention.

## 5. Recommended Interactivity (Actions)

1.  **Filter Action:** In the Executive Overview, clicking a State on the map should filter all other charts (Condition Bar Chart, Risk Level Distribution) to show data *only* for that state.
2.  **Drill-Down:** Clicking a specific condition (e.g., Heart Bypass) should filter the Hospital Deep-Dive table to show the riskiest hospitals for that specific condition.
