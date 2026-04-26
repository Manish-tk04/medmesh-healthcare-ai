# Databricks notebook source
# MAGIC %md
# MAGIC # MEDMESH — Notebook 02: Trust Scorer
# MAGIC **Role:** Score every hospital record 0–1 for credibility, attach flags and sentence-level citations.
# MAGIC This is **35% of the judging score** — build it well.

# COMMAND ----------

import json
import re
import ast
import mlflow
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, ArrayType, StringType, StructType, StructField
from typing import Tuple, List, Optional

spark = SparkSession.builder.getOrCreate()
spark.sql("USE CATALOG medmesh_catalog")
spark.sql("USE SCHEMA medmesh")

print("✅ Spark ready | Unity Catalog: medmesh_catalog.medmesh")

# COMMAND ----------

# ─── CELL 1: Load facilities_raw ─────────────────────────────────────────────

raw_df = spark.table("medmesh_catalog.medmesh.facilities_raw").toPandas()
print(f"✅ Loaded {len(raw_df):,} rows from facilities_raw")
print("Columns:", raw_df.columns.tolist())

# COMMAND ----------

# ─── CELL 2: Helper — safe list parsing ──────────────────────────────────────

def safe_list(val) -> List[str]:
    """Parse a list from JSON string, Python literal, or return as-is."""
    if isinstance(val, list):
        return val
    if not val or (isinstance(val, float) and pd.isna(val)):
        return []
    try:
        parsed = json.loads(str(val))
        if isinstance(parsed, list):
            return [str(x) for x in parsed]
    except Exception:
        pass
    try:
        parsed = ast.literal_eval(str(val))
        if isinstance(parsed, list):
            return [str(x) for x in parsed]
    except Exception:
        pass
    return []

def safe_str(val) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    return str(val).strip()

def safe_int(val) -> Optional[int]:
    try:
        v = int(float(val))
        return v if v >= 0 else None
    except Exception:
        return None

def sentences_from(text: str) -> List[str]:
    """Split text into sentences, strip, filter blanks."""
    return [s.strip() for s in re.split(r'[.!?;]', text) if s.strip()]

# COMMAND ----------

# ─── CELL 3: Core Trust Scoring Engine ───────────────────────────────────────

# Medical standards cross-reference (also used by Validator Agent)
SPECIALTY_REQUIREMENTS = {
    "surgery":           {"staff": ["anesthesiologist", "anaesthesiologist", "surgeon"],
                          "equipment": ["operation_theatre", "anesthesia_machine"]},
    "dialysis":          {"staff": ["nephrologist"],
                          "equipment": ["dialysis_machine"]},
    "nicu":              {"staff": ["neonatologist", "pediatrician"],
                          "equipment": ["nicu_incubator", "ventilator"],
                          "min_beds": 4},
    "cardiology":        {"staff": ["cardiologist"],
                          "equipment": ["ecg", "echocardiogram"]},
    "oncology":          {"staff": ["oncologist"],
                          "equipment": ["chemotherapy_facility"],
                          "min_beds": 15},
    "radiology":         {"staff": ["radiologist"],
                          "equipment": ["mri", "ct_scan", "xray"]},
    "emergency":         {"staff": [],
                          "min_beds": 5},
    "icu":               {"staff": ["intensivist"],
                          "min_beds": 4},
}

VAGUE_TERMS = [
    "may have", "reportedly", "sometimes", "possibly", "we think",
    "believed to", "rumored", "allegedly", "unclear", "uncertain",
    "not confirmed", "unverified", "might have",
]

OVERCLAIM_THRESHOLD = {"specialty_count": 5, "max_beds": 20}
SUSPICIOUS_BED_RATIO = 0.05   # ICU > 50% of total beds is suspicious


def find_citation(sentences: List[str], keywords: List[str]) -> Optional[str]:
    """Find first sentence containing any keyword."""
    for sent in sentences:
        if any(kw.lower() in sent.lower() for kw in keywords):
            return sent
    return None


def calculate_trust_score(row: dict) -> Tuple[float, List[str], List[str]]:
    """
    Returns (score: float 0-1, flags: List[str], citations: List[str])

    Deductions:
      - Surgery without anesthesiologist       -0.25
      - ICU claimed, zero ICU beds             -0.20
      - Equipment without required specialist  -0.15 each (cap 0.30)
      - Overclaiming (many specs, few beds)    -0.20
      - 24x7 + part-time staff contradiction   -0.15
      - Suspicious ICU ratio (>50% of total)   -0.10
      - Vague language                         -0.05 per term (cap 0.20)
      - Missing location data                  -0.10
      - Missing facility name                  -0.10
      - ICU beds > total beds                  -0.15
    """
    score  = 1.0
    flags: List[str]     = []
    citations: List[str] = []

    notes     = safe_str(row.get("raw_notes"))
    sents     = sentences_from(notes)
    specs     = safe_list(row.get("specialties"))
    equip     = safe_list(row.get("equipment"))
    staff_raw = safe_list(row.get("staff"))
    beds      = safe_int(row.get("beds_total"))
    icu_beds  = safe_int(row.get("icu_beds"))
    has_24x7  = bool(row.get("has_24x7"))

    specs_str  = " ".join(specs).lower()
    equip_str  = " ".join(equip).lower()
    staff_str  = " ".join(staff_raw).lower()
    combined   = f"{specs_str} {equip_str} {staff_str} {notes}".lower()

    # ── Rule 1: Advanced surgery without anesthesiologist ─────────────────────
    surgery_kw = ["surgery", "surgical", "operation theatre", "ot", "operation"]
    if any(kw in specs_str for kw in surgery_kw):
        anesthesia_kw = ["anesthesiologist", "anaesthesiologist", "anaesthetist"]
        if not any(kw in staff_str for kw in anesthesia_kw):
            score -= 0.25
            flags.append("SURGERY_WITHOUT_ANESTHESIOLOGIST")
            cite = find_citation(sents, surgery_kw)
            if cite:
                citations.append(f"[Claim] {cite}")

    # ── Rule 2: ICU claimed but zero ICU beds ─────────────────────────────────
    icu_kw = ["icu", "intensive care", "critical care"]
    if any(kw in specs_str or kw in notes.lower() for kw in icu_kw):
        if icu_beds is None or icu_beds == 0:
            score -= 0.20
            flags.append("ICU_CLAIMED_NO_BEDS_RECORDED")
            cite = find_citation(sents, icu_kw)
            if cite:
                citations.append(f"[Claim] {cite}")

    # ── Rule 3: ICU beds > total beds (data error) ────────────────────────────
    if icu_beds and beds and icu_beds > beds:
        score -= 0.15
        flags.append(f"ICU_BEDS_EXCEED_TOTAL: icu={icu_beds} > total={beds}")
        citations.append(f"[DataError] ICU beds ({icu_beds}) exceeds total beds ({beds})")

    # ── Rule 4: Suspicious ICU ratio (ICU > 50% of total) ────────────────────
    if icu_beds and beds and beds > 0:
        ratio = icu_beds / beds
        if ratio > 0.5:
            score -= 0.10
            flags.append(f"SUSPICIOUS_ICU_RATIO: {ratio:.0%} of beds are ICU")

    # ── Rule 5: Equipment without required specialist ─────────────────────────
    equipment_staff_pairs = [
        (["mri", "ct_scan"],            ["radiologist"],
         "MRI/CT without radiologist"),
        (["dialysis_machine"],          ["nephrologist"],
         "Dialysis machine without nephrologist"),
        (["nicu_incubator"],            ["neonatologist", "pediatrician"],
         "NICU equipment without neonatologist"),
        (["chemotherapy_facility"],     ["oncologist"],
         "Chemotherapy facility without oncologist"),
    ]
    eq_penalty = 0.0
    for eq_list, staff_list, label in equipment_staff_pairs:
        if any(eq in equip_str for eq in eq_list):
            if not any(s in staff_str for s in staff_list):
                if eq_penalty < 0.30:
                    score -= 0.15
                    eq_penalty += 0.15
                    flags.append(f"EQUIPMENT_WITHOUT_SPECIALIST: {label}")
                    cite = find_citation(sents, eq_list)
                    if cite:
                        citations.append(f"[Claim] {cite}")

    # ── Rule 6: Overclaiming — many specialties, very few beds ───────────────
    spec_count = len(specs)
    if spec_count >= OVERCLAIM_THRESHOLD["specialty_count"]:
        b = beds or 0
        if b < OVERCLAIM_THRESHOLD["max_beds"]:
            score -= 0.20
            flags.append(
                f"OVERCLAIMING: {spec_count} specialties but only {b} beds"
            )
            citations.append(
                f"[Discrepancy] Facility lists {spec_count} specialties "
                f"with only {b} beds"
            )

    # ── Rule 7: 24x7 claim contradicts part-time staff ────────────────────────
    if has_24x7:
        part_time_kw = ["part-time", "part time", "visiting", "outreach",
                        "available on call", "not resident"]
        if any(kw in notes.lower() for kw in part_time_kw):
            score -= 0.15
            flags.append("24x7_CLAIM_CONTRADICTS_PARTTIME_STAFF")
            cite = find_citation(sents, part_time_kw)
            if cite:
                citations.append(f"[Contradiction] {cite}")

    # ── Rule 8: Vague language ────────────────────────────────────────────────
    vague_penalty = 0.0
    vague_found: List[str] = []
    for term in VAGUE_TERMS:
        if term in notes.lower():
            vague_found.append(term)
            if vague_penalty < 0.20:
                score -= 0.05
                vague_penalty += 0.05
    if vague_found:
        flags.append(f"VAGUE_LANGUAGE: {vague_found}")
        for term in vague_found[:3]:
            cite = find_citation(sents, [term])
            if cite:
                citations.append(f"[Uncertain] {cite}")

    # ── Rule 9: Missing location data ────────────────────────────────────────
    district = safe_str(row.get("district"))
    state    = safe_str(row.get("state"))
    if not district and not state:
        score -= 0.10
        flags.append("MISSING_LOCATION_DATA")
    elif not district:
        score -= 0.05
        flags.append("MISSING_DISTRICT")

    # ── Rule 10: Missing facility name ───────────────────────────────────────
    if not safe_str(row.get("facility_name")):
        score -= 0.10
        flags.append("MISSING_FACILITY_NAME")

    # ── Positive evidence boost ───────────────────────────────────────────────
    if score >= 0.8:
        if staff_raw:
            citations.append(f"[Verified] Named staff: {', '.join(staff_raw[:2])}")
        if beds and beds > 0:
            citations.append(f"[Verified] Bed count on record: {beds}")

    score = max(0.0, min(1.0, round(score, 2)))
    return score, flags, citations

# COMMAND ----------

# ─── CELL 4: Smoke Test on 5 rows ────────────────────────────────────────────

print("🔬 SMOKE TEST — 5 sample rows:")
for i, row in raw_df.head(5).iterrows():
    s, f, c = calculate_trust_score(row.to_dict())
    print(f"\n  [{i}] {safe_str(row.get('facility_name'))[:50]}")
    print(f"       Score: {s}  Flags: {f}")
    print(f"       Citations: {c[:2]}")

# COMMAND ----------

# ─── CELL 5: Batch Trust Scoring with MLflow ─────────────────────────────────

scores_list:     List[float]       = []
flags_list:      List[List[str]]   = []
citations_list:  List[List[str]]   = []

with mlflow.start_run(run_name="medmesh_trust_scorer") as run:
    mlflow.set_tag("component",  "trust_scorer")
    mlflow.set_tag("dataset",    "facilities_raw")

    for i, row in raw_df.iterrows():
        score, flags, citations = calculate_trust_score(row.to_dict())
        scores_list.append(score)
        flags_list.append(flags)
        citations_list.append(citations)

        if (i + 1) % 500 == 0 or (i + 1) == len(raw_df):
            avg = sum(scores_list) / len(scores_list)
            pct = ((i + 1) / len(raw_df)) * 100
            print(f"  [{i+1:>5}/{len(raw_df)}] {pct:.1f}%  avg_trust={avg:.3f}")
            mlflow.log_metric("rows_scored",     i + 1)
            mlflow.log_metric("avg_trust_score", round(avg, 4))

    # Final metrics
    final_avg = sum(scores_list) / len(scores_list)
    flag_counts = {}
    for flist in flags_list:
        for f in flist:
            key = f.split(":")[0]
            flag_counts[key] = flag_counts.get(key, 0) + 1

    mlflow.log_metric("total_records",         len(scores_list))
    mlflow.log_metric("final_avg_trust_score", round(final_avg, 4))
    mlflow.log_metric("high_trust_gte_08",     sum(1 for s in scores_list if s >= 0.8))
    mlflow.log_metric("low_trust_lt_04",       sum(1 for s in scores_list if s < 0.4))
    mlflow.log_dict(flag_counts, "flag_distribution.json")

    print(f"\n✅ Scoring complete.")
    print(f"   Average trust score:  {final_avg:.3f}")
    print(f"   High trust (≥0.8):    {sum(1 for s in scores_list if s >= 0.8):,}")
    print(f"   Low trust  (<0.4):    {sum(1 for s in scores_list if s < 0.4):,}")
    print(f"   MLflow run ID: {run.info.run_id}")

# COMMAND ----------

# ─── CELL 6: Merge Scores Back into DataFrame ─────────────────────────────────

raw_df["trust_score"]     = scores_list
raw_df["trust_flags"]     = [json.dumps(f) for f in flags_list]
raw_df["trust_citations"] = [json.dumps(c) for c in citations_list]

print("✅ Trust columns added. Sample:")
print(raw_df[["facility_name", "trust_score", "trust_flags"]].head(5).to_string())

# COMMAND ----------

# ─── CELL 7: Save facilities_scored to Delta Lake ────────────────────────────

# Prepare for Spark
df_scored = raw_df.copy()
for col in ["specialties", "equipment", "staff"]:
    df_scored[col] = df_scored[col].apply(
        lambda x: json.dumps(x) if isinstance(x, list) else (x if x else "[]")
    )

# Ensure numeric types
df_scored["trust_score"] = df_scored["trust_score"].astype(float)
for int_col in ["beds_total", "icu_beds"]:
    df_scored[int_col] = pd.to_numeric(df_scored[int_col], errors="coerce")

spark_scored = spark.createDataFrame(df_scored)
spark_scored.write.format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .saveAsTable("medmesh_catalog.medmesh.facilities_scored")

count = spark.table("medmesh_catalog.medmesh.facilities_scored").count()
print(f"✅ Saved {count:,} rows → medmesh_catalog.medmesh.facilities_scored")

# COMMAND ----------

# ─── CELL 8: Trust Score Distribution Report ──────────────────────────────────

buckets = {
    "Excellent (0.9–1.0)": sum(1 for s in scores_list if s >= 0.9),
    "Good      (0.7–0.9)": sum(1 for s in scores_list if 0.7 <= s < 0.9),
    "Fair      (0.5–0.7)": sum(1 for s in scores_list if 0.5 <= s < 0.7),
    "Poor      (0.3–0.5)": sum(1 for s in scores_list if 0.3 <= s < 0.5),
    "Very Low  (0.0–0.3)": sum(1 for s in scores_list if s < 0.3),
}

print("\n" + "=" * 55)
print("MEDMESH TRUST SCORE DISTRIBUTION")
print("=" * 55)
for label, cnt in buckets.items():
    bar = "█" * int((cnt / len(scores_list)) * 40)
    pct = (cnt / len(scores_list)) * 100
    print(f"  {label}: {cnt:>5,} ({pct:.1f}%)  {bar}")

print("\nTOP FLAG TYPES:")
sorted_flags = sorted(flag_counts.items(), key=lambda x: -x[1])
for flag, cnt in sorted_flags[:10]:
    print(f"  {flag:<45} {cnt:>5,}")

print("=" * 55)
print("✅ NOTEBOOK 02 COMPLETE — Proceed to 03_vector_search_setup.ipynb")
