-- sql/queries.sql — Analysis queries for CMS HRRP hospital readmission data
-- Updated: uses measure_name (not condition), no hospital_type references

-- Q1: Overall at-risk rate
SELECT
    COUNT(*) AS total_records,
    SUM(at_risk) AS at_risk_count,
    ROUND(100.0 * SUM(at_risk) / COUNT(*), 2) AS at_risk_rate_pct
FROM readmission_stats;

-- Q2: At-risk rate by condition (measure_name), sorted descending
SELECT
    measure_name,
    COUNT(*) AS total,
    SUM(at_risk) AS at_risk_count,
    ROUND(100.0 * SUM(at_risk) / COUNT(*), 2) AS at_risk_rate_pct
FROM readmission_stats
GROUP BY measure_name
ORDER BY at_risk_rate_pct DESC;

-- Q3: Top 5 states by at-risk rate
SELECT
    h.state,
    COUNT(*) AS total,
    SUM(rs.at_risk) AS at_risk_count,
    ROUND(100.0 * SUM(rs.at_risk) / COUNT(*), 2) AS at_risk_rate_pct
FROM readmission_stats rs
JOIN hospitals h ON rs.facility_id = h.facility_id
GROUP BY h.state
ORDER BY at_risk_rate_pct DESC
LIMIT 5;

-- Q4: Risk level breakdown (from model predictions)
SELECT
    risk_level,
    COUNT(*) AS count,
    ROUND(100.0 * AVG(risk_score), 2) AS avg_risk_score_pct
FROM model_predictions
GROUP BY risk_level
ORDER BY avg_risk_score_pct DESC;
