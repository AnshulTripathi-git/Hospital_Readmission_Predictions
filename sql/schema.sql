-- sql/schema.sql — Database schema for CMS HRRP hospital readmission data
-- Updated for real CMS dataset structure (no hospital_type column)

-- Drop existing tables if they exist
DROP TABLE IF EXISTS model_predictions;
DROP TABLE IF EXISTS readmission_stats;
DROP TABLE IF EXISTS hospitals;

-- Table 1: hospitals (unique hospital identifiers)
CREATE TABLE hospitals (
    facility_id   TEXT PRIMARY KEY,
    facility_name TEXT NOT NULL,
    state         TEXT NOT NULL
);

-- Table 2: readmission_stats (per hospital, per condition metrics)
CREATE TABLE readmission_stats (
    id                        INTEGER PRIMARY KEY AUTOINCREMENT,
    facility_id               TEXT NOT NULL,
    measure_name              TEXT NOT NULL,
    number_of_discharges      INTEGER,
    number_of_readmissions    INTEGER,
    excess_readmission_ratio  REAL,
    predicted_readmission_rate REAL,
    expected_readmission_rate REAL,
    readmission_gap           REAL,
    readmission_burden        REAL,
    at_risk                   INTEGER,
    FOREIGN KEY (facility_id) REFERENCES hospitals(facility_id)
);

-- Table 3: model_predictions (ML model output)
CREATE TABLE model_predictions (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    facility_id  TEXT,
    actual       INTEGER,
    predicted    INTEGER,
    risk_score   REAL,
    risk_level   TEXT,
    predicted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
