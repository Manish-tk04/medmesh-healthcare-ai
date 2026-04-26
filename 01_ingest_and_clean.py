# Databricks notebook source
# MAGIC %md
# MAGIC # MEDMESH — Notebook 01: Ingest & Clean
# MAGIC **Role:** Load Excel dataset, normalize columns, extract structured fields via LLM, save to Delta Lake.

# COMMAND ----------

# MAGIC %pip install openpyxl pydantic databricks-sdk sentence-transformers
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# ─── CELL 1: Imports ──────────────────────────────────────────────────────────
import pandas as pd
import json
import re
import time
import ast
from typing import Optional, List
from pydantic import BaseModel, ValidationError

print("✅ Imports OK")

# COMMAND ----------

# ─── CELL 2: Create Unity Catalog + Schema ────────────────────────────────────
from pyspark.sql import SparkSession
spark = SparkSession.builder.getOrCreate()

spark.sql("CREATE CATALOG IF NOT EXISTS medmesh_catalog")
spark.sql("USE CATALOG medmesh_catalog")
spark.sql("CREATE SCHEMA IF NOT EXISTS medmesh_catalog.medmesh")
spark.sql("USE SCHEMA medmesh_catalog.medmesh")

print("✅ Catalog and schema ready: medmesh_catalog.medmesh")

# COMMAND ----------

# ─── CELL 3: Load Excel Dataset ───────────────────────────────────────────────
# Upload file to DBFS first:  File → Upload to DBFS → /FileStore/medmesh/

DATASET_PATH = "/dbfs/FileStore/medmesh/VF_Hackathon_Dataset_India_Large.xlsx"

try:
    df = pd.read_excel(DATASET_PATH)
    print(f"✅ Loaded dataset: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print("\n📋 COLUMNS FOUND:")
    for i, col in enumerate(df.columns.tolist()):
        print(f"  [{i:02d}] {col!r}  dtype={df[col].dtype}  nulls={df[col].isna().sum()}")
    print("\n📄 SAMPLE ROW:")
    print(df.iloc[0].to_dict())
except FileNotFoundError:
    raise FileNotFoundError(
        f"Dataset not found at {DATASET_PATH}.\n"
        "Go to Databricks UI → Data → Upload File → /FileStore/medmesh/"
    )

# COMMAND ----------

# ─── CELL 4: Adaptive Column Mapping ─────────────────────────────────────────
# This auto-detects columns from whatever names exist in the Excel file.

def detect_column(candidates: List[str], df_cols: List[str]) -> Optional[str]:
    """Return first column name that matches any candidate pattern (case-insensitive)."""
    df_cols_lower = {c.lower(): c for c in df_cols}
    for cand in candidates:
        for lower_col, orig_col in df_cols_lower.items():
            if cand.lower() in lower_col or lower_col in cand.lower():
                return orig_col
    return None

cols = df.columns.tolist()

COLUMN_MAP = {
    "facility_name": detect_column(
        ["facility name", "hospital name", "name of hospital", "facility", "hospital", "name"], cols),
    "district":      detect_column(
        ["district", "dist", "taluka", "tehsil", "block"], cols),
    "state":         detect_column(
        ["state", "province", "region"], cols),
    "pin_code":      detect_column(
        ["pin", "pincode", "postal", "zip", "post code"], cols),
    "lat":           detect_column(
        ["lat", "latitude", "geo_lat", "y_coord"], cols),
    "lon":           detect_column(
        ["lon", "long", "longitude", "geo_lon", "x_coord"], cols),
    "facility_type": detect_column(
        ["type", "facility type", "hospital type", "ownership", "sector"], cols),
    "beds_total":    detect_column(
        ["beds", "total beds", "bed count", "no of beds", "number of beds"], cols),
    "icu_beds":      detect_column(
        ["icu", "icu beds", "intensive care", "critical care beds"], cols),
    "raw_notes":     detect_column(
        ["notes", "remarks", "description", "details", "comments",
         "additional", "info", "narrative", "text"], cols),
}

print("🗺️  COLUMN MAPPING:")
for target, source in COLUMN_MAP.items():
    status = "✅" if source else "⚠️  NOT FOUND"
    print(f"  {target:<20} ← {source!r:30} {status}")

# COMMAND ----------

# ─── CELL 5: Apply Mapping & Normalize ───────────────────────────────────────

def map_and_normalize(df: pd.DataFrame, column_map: dict) -> pd.DataFrame:
    out = pd.DataFrame()
    out["id"] = df.index.astype(str)

    for target, source in column_map.items():
        if source and source in df.columns:
            out[target] = df[source]
        else:
            # Fill with appropriate defaults
            if target in ("lat", "lon", "beds_total", "icu_beds"):
                out[target] = None
            elif target == "raw_notes":
                out[target] = ""
            else:
                out[target] = ""

    # Normalize facility_type
    def normalize_type(val: str) -> str:
        if not val or pd.isna(val):
            return "unknown"
        v = str(val).strip().lower()
        if any(k in v for k in ["govt", "government", "public", "phc", "chc", "district hospital"]):
            return "government"
        if any(k in v for k in ["private", "pvt", "clinic", "nursing home"]):
            return "private"
        if any(k in v for k in ["trust", "ngo", "charitable", "mission", "society"]):
            return "trust"
        return "unknown"

    out["facility_type"] = out.get("facility_type", pd.Series(["unknown"] * len(out))).apply(
        lambda x: normalize_type(str(x)) if not pd.isna(x) else "unknown"
    )

    # Normalize numerics
    for num_col in ["beds_total", "icu_beds"]:
        if num_col in out:
            out[num_col] = pd.to_numeric(out[num_col], errors="coerce").astype("Int64")

    for float_col in ["lat", "lon"]:
        if float_col in out:
            out[float_col] = pd.to_numeric(out[float_col], errors="coerce")

    # Clean string cols
    for str_col in ["facility_name", "district", "state", "pin_code"]:
        if str_col in out:
            out[str_col] = out[str_col].fillna("").astype(str).str.strip()

    out["raw_notes"] = out["raw_notes"].fillna("").astype(str).str.strip()

    return out

df_clean = map_and_normalize(df, COLUMN_MAP)

# Initialize extraction columns
df_clean["specialties"] = [[] for _ in range(len(df_clean))]
df_clean["equipment"]   = [[] for _ in range(len(df_clean))]
df_clean["staff"]       = [[] for _ in range(len(df_clean))]
df_clean["has_24x7"]    = False

print(f"✅ Normalized dataframe: {df_clean.shape}")
print(df_clean.dtypes)
print(df_clean.head(2))

# COMMAND ----------

# ─── CELL 6: LLM Extraction via Databricks Foundation Model API ───────────────
import mlflow.deployments

llm_client = mlflow.deployments.get_deploy_client("databricks")
ENDPOINT = "databricks-meta-llama-3-1-8b-instruct"

EXTRACTION_PROMPT_TEMPLATE = """You are a medical data parser. Extract structured information from the hospital description below.

Return ONLY valid JSON with these exact keys:
{{
  "specialties": ["list of medical specialties in lowercase, e.g. dialysis, cardiology, nicu, oncology, emergency, maternity"],
  "equipment": ["list of equipment mentioned in lowercase with underscores, e.g. mri, ventilator, dialysis_machine, ecg, operation_theatre"],
  "staff": ["list of staff/doctor mentions, e.g. Dr. Sharma - Cardiologist, 2 nephrologists"],
  "has_24x7": true or false
}}

Rules:
- Use lowercase with underscores for list items (e.g. "operation_theatre" not "Operation Theatre")
- Only include items EXPLICITLY mentioned, not inferred
- has_24x7 = true only if 24/7, 24x7, round-the-clock, or all-day availability is stated
- Return empty lists [] if nothing found
- Return ONLY the JSON object, no markdown, no explanation

Hospital description:
{notes}

JSON:"""

def extract_from_notes(notes_text: str) -> dict:
    """Call LLM to extract structured fields from raw notes."""
    empty = {"specialties": [], "equipment": [], "staff": [], "has_24x7": False}

    if not notes_text or len(str(notes_text).strip()) < 10:
        return empty

    prompt = EXTRACTION_PROMPT_TEMPLATE.format(notes=str(notes_text)[:800])

    try:
        response = llm_client.predict(
            endpoint=ENDPOINT,
            inputs={"messages": [{"role": "user", "content": prompt}]}
        )
        text = response["choices"][0]["message"]["content"].strip()

        # Strip markdown fences if present
        text = re.sub(r"```json|```", "", text).strip()

        # Extract JSON object
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if not match:
            return empty

        parsed = json.loads(match.group())

        # Sanitize
        return {
            "specialties": [str(s).lower().strip() for s in parsed.get("specialties", []) if s],
            "equipment":   [str(e).lower().strip().replace(" ", "_")
                            for e in parsed.get("equipment", []) if e],
            "staff":       [str(s).strip() for s in parsed.get("staff", []) if s],
            "has_24x7":    bool(parsed.get("has_24x7", False)),
        }
    except Exception as ex:
        # Silent fail — don't break the pipeline
        return empty

# Quick smoke test
test_notes = ("This PHC has dialysis unit with 2 Fresenius machines. "
              "Dr. Mehta (Nephrologist) available Mon-Sat. "
              "Emergency trauma ward with 24x7 services. "
              "MRI scanner operational since 2022.")
print("🔬 Smoke test extraction:")
print(json.dumps(extract_from_notes(test_notes), indent=2))

# COMMAND ----------

# ─── CELL 7: Batch Extraction (100 rows at a time, checkpointed) ──────────────

BATCH_SIZE = 50
CHECKPOINT_TABLE = "medmesh_catalog.medmesh.extraction_checkpoint"

# Load existing checkpoint if available
try:
    ckpt_df = spark.table(CHECKPOINT_TABLE).toPandas()
    done_ids = set(ckpt_df["id"].astype(str).tolist())
    print(f"📂 Checkpoint found — {len(done_ids)} rows already processed")
except Exception:
    ckpt_df = pd.DataFrame()
    done_ids = set()
    print("📂 No checkpoint — starting fresh")

results_cache = {}
if not ckpt_df.empty:
    for _, row in ckpt_df.iterrows():
        results_cache[str(row["id"])] = {
            "specialties": ast.literal_eval(row["specialties"]) if isinstance(row["specialties"], str) else row["specialties"],
            "equipment":   ast.literal_eval(row["equipment"])   if isinstance(row["equipment"], str)   else row["equipment"],
            "staff":       ast.literal_eval(row["staff"])       if isinstance(row["staff"], str)       else row["staff"],
            "has_24x7":    bool(row["has_24x7"]),
        }

rows_to_process = df_clean[~df_clean["id"].isin(done_ids)].copy()
total = len(rows_to_process)
print(f"🔄 Rows to process: {total}")

# Process in batches
new_results = []
errors = 0

with mlflow.start_run(run_name="medmesh_llm_extraction"):
    for batch_start in range(0, total, BATCH_SIZE):
        batch = rows_to_process.iloc[batch_start : batch_start + BATCH_SIZE]
        batch_results = []

        for _, row in batch.iterrows():
            extracted = extract_from_notes(row["raw_notes"])
            entry = {
                "id":          row["id"],
                "specialties": str(extracted["specialties"]),
                "equipment":   str(extracted["equipment"]),
                "staff":       str(extracted["staff"]),
                "has_24x7":    extracted["has_24x7"],
            }
            batch_results.append(entry)
            results_cache[row["id"]] = extracted

        new_results.extend(batch_results)

        # Checkpoint after each batch
        batch_spark = spark.createDataFrame(pd.DataFrame(batch_results))
        batch_spark.write.format("delta").mode("append").saveAsTable(CHECKPOINT_TABLE)

        processed = min(batch_start + BATCH_SIZE, total)
        pct = (processed / total) * 100 if total > 0 else 100
        print(f"  ✅ Batch {batch_start}–{processed} / {total} ({pct:.1f}%)")

        mlflow.log_metric("rows_processed", processed)

        time.sleep(1.5)  # Rate limit buffer

    mlflow.log_metric("total_rows", total)
    mlflow.log_metric("extraction_errors", errors)

print(f"\n✅ Extraction complete. {len(results_cache)} records in cache.")

# COMMAND ----------

# ─── CELL 8: Merge Extraction Results Back into df_clean ─────────────────────

for idx, row in df_clean.iterrows():
    rid = row["id"]
    if rid in results_cache:
        extracted = results_cache[rid]
        df_clean.at[idx, "specialties"] = extracted["specialties"]
        df_clean.at[idx, "equipment"]   = extracted["equipment"]
        df_clean.at[idx, "staff"]       = extracted["staff"]
        df_clean.at[idx, "has_24x7"]    = extracted["has_24x7"]

# Verify
sample = df_clean[df_clean["specialties"].apply(len) > 0].head(3)
print("🔍 Sample rows with extracted data:")
for _, r in sample.iterrows():
    print(f"  {r['facility_name'][:50]}: specialties={r['specialties']}, has_24x7={r['has_24x7']}")

# COMMAND ----------

# ─── CELL 9: Build embedding_text for Vector Search ──────────────────────────

def build_embedding_text(row) -> str:
    """Construct a rich plain-text string for embedding."""
    parts = [
        f"Facility: {row.get('facility_name', '')}",
        f"Location: {row.get('district', '')}, {row.get('state', '')}",
        f"Type: {row.get('facility_type', '')}",
        f"Specialties: {', '.join(row.get('specialties', []))}",
        f"Equipment: {', '.join(row.get('equipment', []))}",
        f"Staff: {', '.join(list(row.get('staff', []))[:5])}",
        f"Beds: {row.get('beds_total', 'unknown')}, ICU: {row.get('icu_beds', 'unknown')}",
        f"24x7: {'yes' if row.get('has_24x7') else 'no'}",
        f"Notes: {str(row.get('raw_notes', ''))[:300]}",
    ]
    # Only include parts where there's actual content after the colon
    return " | ".join(p for p in parts if p.split(": ", 1)[-1].strip())

df_clean["embedding_text"] = df_clean.apply(build_embedding_text, axis=1)

print("✅ embedding_text created.")
print("Sample:", df_clean["embedding_text"].iloc[0][:200])

# COMMAND ----------

# ─── CELL 10: Save to Delta Lake ─────────────────────────────────────────────

# Convert list columns to JSON strings for Spark compatibility
df_for_spark = df_clean.copy()
for list_col in ["specialties", "equipment", "staff"]:
    df_for_spark[list_col] = df_for_spark[list_col].apply(
        lambda x: json.dumps(x) if isinstance(x, list) else "[]"
    )

# Convert nullable int columns
for int_col in ["beds_total", "icu_beds"]:
    df_for_spark[int_col] = pd.to_numeric(df_for_spark[int_col], errors="coerce")

spark_df = spark.createDataFrame(df_for_spark)
spark_df.write.format("delta").mode("overwrite") \
    .option("overwriteSchema", "true") \
    .saveAsTable("medmesh_catalog.medmesh.facilities_raw")

count = spark.table("medmesh_catalog.medmesh.facilities_raw").count()
print(f"✅ Saved {count:,} records → medmesh_catalog.medmesh.facilities_raw")

# COMMAND ----------

# ─── CELL 11: Data Quality Report ────────────────────────────────────────────

print("=" * 60)
print("MEDMESH DATA QUALITY REPORT — 01_ingest_and_clean")
print("=" * 60)
print(f"Total records:         {len(df_clean):,}")
print(f"With facility name:    {(df_clean['facility_name'] != '').sum():,}")
print(f"With district:         {(df_clean['district'] != '').sum():,}")
print(f"With state:            {(df_clean['state'] != '').sum():,}")
print(f"With raw notes:        {(df_clean['raw_notes'].str.len() > 10).sum():,}")
print(f"With specialties:      {(df_clean['specialties'].apply(len) > 0).sum():,}")
print(f"With equipment:        {(df_clean['equipment'].apply(len) > 0).sum():,}")
print(f"With staff listed:     {(df_clean['staff'].apply(len) > 0).sum():,}")
print(f"With beds count:       {df_clean['beds_total'].notna().sum():,}")
print(f"24x7 facilities:       {df_clean['has_24x7'].sum():,}")
print(f"With lat/lon:          {df_clean['lat'].notna().sum():,}")
print("=" * 60)
print("✅ NOTEBOOK 01 COMPLETE — Proceed to 02_trust_scorer.ipynb")
