# Databricks notebook source
# MAGIC %md
# MAGIC # MEDMESH — Notebook 05: Medical Gap Detector
# MAGIC **Role:** Identify districts that are medical deserts — lacking one or more
# MAGIC critical specialties. Drives the impact map in Teammate 3's UI.
# MAGIC Produces `medmesh_catalog.medmesh.gap_report`.

# COMMAND ----------

import json
import ast
import mlflow
import pandas as pd
import numpy as np
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from typing import List, Dict, Any

spark = SparkSession.builder.getOrCreate()
spark.sql("USE CATALOG medmesh_catalog")
spark.sql("USE SCHEMA medmesh")

print("✅ Gap Detector ready")

# COMMAND ----------

# ─── CELL 1: Load Scored Facilities ──────────────────────────────────────────

facilities_df = spark.table("medmesh_catalog.medmesh.facilities_scored").toPandas()
print(f"✅ Loaded {len(facilities_df):,} facilities")

# COMMAND ----------

# ─── CELL 2: Parse List Columns ──────────────────────────────────────────────

def safe_list(val) -> List[str]:
    if isinstance(val, list):
        return val
    if not val or (isinstance(val, float) and pd.isna(val)):
        return []
    try:
        return json.loads(str(val))
    except Exception:
        pass
    try:
        return ast.literal_eval(str(val))
    except Exception:
        return []

facilities_df["specialties_list"] = facilities_df["specialties"].apply(safe_list)
facilities_df["trust_score"]       = pd.to_numeric(facilities_df["trust_score"], errors="coerce").fillna(0.5)
facilities_df["beds_total"]        = pd.to_numeric(facilities_df["beds_total"], errors="coerce").fillna(0)

# Normalize district/state (strip whitespace, title case)
facilities_df["district"] = facilities_df["district"].fillna("").str.strip().str.title()
facilities_df["state"]    = facilities_df["state"].fillna("").str.strip().str.title()

# Drop rows with no location
facilities_df = facilities_df[facilities_df["state"] != ""].copy()
print(f"✅ After location filter: {len(facilities_df):,} rows")

# COMMAND ----------

# ─── CELL 3: Define Critical Specialties ─────────────────────────────────────

CRITICAL_SPECIALTIES = {
    "dialysis":   ["dialysis", "haemodialysis", "hemodialysis"],
    "nicu":       ["nicu", "neonatal", "newborn intensive"],
    "oncology":   ["oncology", "cancer", "chemotherapy"],
    "cardiology": ["cardiology", "cardiac", "heart"],
    "emergency":  ["emergency", "trauma", "casualty", "accident"],
    "icu":        ["icu", "intensive care", "critical care"],
    "maternity":  ["maternity", "obstetrics", "gynecology", "gynaecology",
                   "delivery", "labour ward"],
    "blood_bank": ["blood bank", "blood_bank", "transfusion"],
}

def has_specialty(specialty_list: List[str], keywords: List[str]) -> bool:
    combined = " ".join(specialty_list).lower()
    return any(kw in combined for kw in keywords)

# COMMAND ----------

# ─── CELL 4: District-Level Aggregation ──────────────────────────────────────

district_records: Dict[tuple, Dict] = {}

for _, row in facilities_df.iterrows():
    district = row["district"] or "Unknown"
    state    = row["state"]
    key      = (district, state)

    if key not in district_records:
        district_records[key] = {
            "district":           district,
            "state":              state,
            "total_facilities":   0,
            "govt_facilities":    0,
            "private_facilities": 0,
            "trust_scores":       [],
            "total_beds":         0,
            "has_24x7_count":     0,
            "lat_values":         [],
            "lon_values":         [],
        }
        for spec_key in CRITICAL_SPECIALTIES:
            district_records[key][spec_key] = 0   # facility count per specialty

    rec = district_records[key]
    rec["total_facilities"] += 1

    ftype = str(row.get("facility_type", "")).lower()
    if "government" in ftype:
        rec["govt_facilities"] += 1
    elif "private" in ftype:
        rec["private_facilities"] += 1

    rec["trust_scores"].append(float(row["trust_score"]))
    rec["total_beds"] += int(row["beds_total"]) if row["beds_total"] else 0

    if row.get("has_24x7"):
        rec["has_24x7_count"] += 1

    lat = row.get("lat")
    lon = row.get("lon")
    if pd.notna(lat) and pd.notna(lon):
        rec["lat_values"].append(float(lat))
        rec["lon_values"].append(float(lon))

    specs = row["specialties_list"]
    for spec_key, keywords in CRITICAL_SPECIALTIES.items():
        if has_specialty(specs, keywords):
            rec[spec_key] += 1

print(f"✅ Aggregated {len(district_records):,} unique (district, state) pairs")

# COMMAND ----------

# ─── CELL 5: Compute Gap Score and Severity ───────────────────────────────────

gap_report = []

for (district, state), rec in district_records.items():
    # Which specialties are missing entirely
    missing = [
        spec for spec in CRITICAL_SPECIALTIES
        if rec.get(spec, 0) == 0
    ]
    covered = [
        spec for spec in CRITICAL_SPECIALTIES
        if rec.get(spec, 0) > 0
    ]

    n_total  = len(CRITICAL_SPECIALTIES)
    n_missing = len(missing)

    # Health score 0-100 (higher = better coverage)
    health_score = round(((n_total - n_missing) / n_total) * 100, 1)

    # Weighted severity (emergency/dialysis/nicu missing → worse)
    HIGH_WEIGHT_SPECS = {"emergency", "icu", "dialysis", "nicu", "maternity"}
    weighted_missing = sum(
        2 if s in HIGH_WEIGHT_SPECS else 1 for s in missing
    )

    if weighted_missing >= 8:
        severity = "CRITICAL"
    elif weighted_missing >= 5:
        severity = "HIGH"
    elif weighted_missing >= 2:
        severity = "MODERATE"
    elif weighted_missing >= 1:
        severity = "LOW"
    else:
        severity = "COVERED"

    avg_trust = round(float(np.mean(rec["trust_scores"])) if rec["trust_scores"] else 0.5, 3)

    # Representative coordinates (centroid of facilities in district)
    centroid_lat = round(float(np.mean(rec["lat_values"])), 5) if rec["lat_values"] else None
    centroid_lon = round(float(np.mean(rec["lon_values"])), 5) if rec["lon_values"] else None

    gap_report.append({
        "district":          district,
        "state":             state,
        "health_score":      health_score,
        "severity":          severity,
        "total_facilities":  rec["total_facilities"],
        "govt_facilities":   rec["govt_facilities"],
        "private_facilities": rec["private_facilities"],
        "total_beds":        rec["total_beds"],
        "has_24x7_count":    rec["has_24x7_count"],
        "avg_trust_score":   avg_trust,
        "missing_specialties": json.dumps(missing),
        "covered_specialties": json.dumps(covered),
        "missing_count":     n_missing,
        "covered_count":     len(covered),
        # Per-specialty facility counts
        **{f"count_{s}": rec.get(s, 0) for s in CRITICAL_SPECIALTIES},
        "centroid_lat":      centroid_lat,
        "centroid_lon":      centroid_lon,
    })

gap_df = pd.DataFrame(gap_report).sort_values("health_score")
print(f"✅ Gap report built: {len(gap_df)} districts")

# COMMAND ----------

# ─── CELL 6: Save to Delta Lake ───────────────────────────────────────────────

spark_gap = spark.createDataFrame(gap_df)
spark_gap.write.format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .saveAsTable("medmesh_catalog.medmesh.gap_report")

count = spark.table("medmesh_catalog.medmesh.gap_report").count()
print(f"✅ Saved {count:,} rows → medmesh_catalog.medmesh.gap_report")

# COMMAND ----------

# ─── CELL 7: District-Level Medical Desert Analysis with MLflow ───────────────

severity_counts = gap_df["severity"].value_counts().to_dict()

with mlflow.start_run(run_name="medmesh_gap_detector"):
    mlflow.set_tag("component", "gap_detector")

    # Log severity distribution
    for sev, cnt in severity_counts.items():
        mlflow.log_metric(f"districts_{sev.lower()}", cnt)

    mlflow.log_metric("total_districts",       len(gap_df))
    mlflow.log_metric("avg_health_score",      round(gap_df["health_score"].mean(), 2))
    mlflow.log_metric("districts_no_emergency", int((gap_df["count_emergency"] == 0).sum()))
    mlflow.log_metric("districts_no_dialysis",  int((gap_df["count_dialysis"]   == 0).sum()))
    mlflow.log_metric("districts_no_nicu",      int((gap_df["count_nicu"]       == 0).sum()))

    # Save top 20 worst districts as artifact
    worst_20 = gap_df.head(20)[
        ["district", "state", "health_score", "severity",
         "total_facilities", "missing_specialties"]
    ].to_dict(orient="records")
    mlflow.log_dict({"worst_districts": worst_20}, "worst_20_districts.json")

    print(f"✅ MLflow run logged")

# COMMAND ----------

# ─── CELL 8: State-Level Rollup ───────────────────────────────────────────────

state_rollup = gap_df.groupby("state").agg(
    total_districts    = ("district",       "count"),
    critical_districts = ("severity",       lambda x: (x == "CRITICAL").sum()),
    high_districts     = ("severity",       lambda x: (x == "HIGH").sum()),
    avg_health_score   = ("health_score",   "mean"),
    total_facilities   = ("total_facilities","sum"),
    total_beds         = ("total_beds",      "sum"),
    avg_trust_score    = ("avg_trust_score", "mean"),
).reset_index().round(2).sort_values("avg_health_score")

spark.createDataFrame(state_rollup).write.format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .saveAsTable("medmesh_catalog.medmesh.state_health_rollup")

print("✅ Saved state_health_rollup")

# COMMAND ----------

# ─── CELL 9: Human-Readable Gap Report ───────────────────────────────────────

print("\n" + "=" * 70)
print("MEDMESH MEDICAL GAP REPORT — DISTRICT LEVEL")
print("=" * 70)

for sev in ["CRITICAL", "HIGH", "MODERATE"]:
    count_sev = severity_counts.get(sev, 0)
    print(f"\n🔴 {sev} GAPS ({count_sev} districts):")
    subset = gap_df[gap_df["severity"] == sev].head(10)
    for _, r in subset.iterrows():
        missing = json.loads(r["missing_specialties"])
        print(f"  {r['district']:<25} {r['state']:<20} "
              f"health={r['health_score']:5.1f}  "
              f"fac={r['total_facilities']:>4}  "
              f"missing={missing}")

print("\n" + "─" * 70)
print("SEVERITY SUMMARY:")
for sev in ["COVERED", "LOW", "MODERATE", "HIGH", "CRITICAL"]:
    bar = "█" * int(severity_counts.get(sev, 0) / max(len(gap_df), 1) * 50)
    print(f"  {sev:<10} {severity_counts.get(sev, 0):>5,}  {bar}")

print("\nSPECIALTY COVERAGE:")
for spec in CRITICAL_SPECIALTIES:
    covered_count = int((gap_df[f"count_{spec}"] > 0).sum())
    pct = (covered_count / len(gap_df)) * 100
    bar = "█" * int(pct / 2)
    print(f"  {spec:<15} {covered_count:>5,}/{len(gap_df):>5,} districts  "
          f"({pct:.0f}%)  {bar}")

print("\n" + "=" * 70)
print("✅ NOTEBOOK 05 COMPLETE")
print("\nAll 5 tables ready:")
print("  medmesh_catalog.medmesh.facilities_raw")
print("  medmesh_catalog.medmesh.facilities_scored")
print("  medmesh_catalog.medmesh.validation_results")
print("  medmesh_catalog.medmesh.gap_report")
print("  medmesh_catalog.medmesh.state_health_rollup")
print("  medmesh_catalog.medmesh.facilities_vs_index  [Vector Search]")
