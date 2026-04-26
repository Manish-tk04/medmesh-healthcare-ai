# Databricks notebook source
# MAGIC %md
# MAGIC # MEDMESH — Notebook 04: Validator Agent
# MAGIC **Role:** Cross-reference every hospital's claimed specialties against
# MAGIC nationally accepted medical standards. Log all evidence to MLflow.
# MAGIC Produces `medmesh_catalog.medmesh.validation_results`.

# COMMAND ----------

# MAGIC %pip install databricks-sdk mlflow
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

import json
import ast
import time
import mlflow
import mlflow.deployments
import pandas as pd
from pyspark.sql import SparkSession
from typing import List, Dict, Any, Optional

spark = SparkSession.builder.getOrCreate()
spark.sql("USE CATALOG medmesh_catalog")
spark.sql("USE SCHEMA medmesh")

llm_client = mlflow.deployments.get_deploy_client("databricks")
LLM_ENDPOINT = "databricks-meta-llama-3-1-8b-instruct"

print("✅ Validator Agent initialised")

# COMMAND ----------

# ─── CELL 1: Medical Standards Definitions ───────────────────────────────────
# Source: NMC / NABH / WHO minimum standards for India

STANDARDS: Dict[str, Dict] = {
    "dialysis": {
        "required_equipment": ["dialysis_machine"],
        "required_staff":     ["nephrologist"],
        "min_beds":           5,
        "description":        "Dialysis requires dedicated machines and a nephrology specialist on-site.",
        "reference":          "NMC Hospital Standards 2023 — Haemodialysis Unit",
    },
    "nicu": {
        "required_equipment": ["nicu_incubator", "ventilator"],
        "required_staff":     ["neonatologist", "pediatrician"],
        "min_beds":           4,
        "description":        "NICU requires incubators, ventilators, and neonatal specialists.",
        "reference":          "NNF NICU Standards 2022",
    },
    "cardiology": {
        "required_equipment": ["ecg", "echocardiogram"],
        "required_staff":     ["cardiologist"],
        "min_beds":           10,
        "description":        "Cardiology unit requires ECG, echo equipment, and a cardiologist.",
        "reference":          "CSI Cardiology Unit Guidelines",
    },
    "emergency_surgery": {
        "required_equipment": ["operation_theatre", "anesthesia_machine"],
        "required_staff":     ["surgeon", "anesthesiologist"],
        "min_beds":           20,
        "description":        "Surgical capability requires OT, anaesthesia, surgeon and anaesthesiologist.",
        "reference":          "NMC Minimum Standards — Surgical Unit",
    },
    "oncology": {
        "required_equipment": ["chemotherapy_facility"],
        "required_staff":     ["oncologist"],
        "min_beds":           15,
        "description":        "Oncology unit requires chemotherapy infrastructure and an oncologist.",
        "reference":          "ICMR Oncology Unit Guidelines 2022",
    },
    "radiology": {
        "required_equipment": ["xray"],
        "required_staff":     ["radiologist"],
        "min_beds":           0,
        "description":        "Any imaging facility requires a licensed radiologist to read reports.",
        "reference":          "AERB Radiation Safety Standards",
    },
    "blood_bank": {
        "required_equipment": ["refrigerator", "blood_storage"],
        "required_staff":     ["pathologist"],
        "min_beds":           0,
        "description":        "Blood banks require cold-chain storage and a licensed pathologist.",
        "reference":          "NACO Blood Bank Guidelines 2021",
    },
    "icu": {
        "required_equipment": ["ventilator", "cardiac_monitor"],
        "required_staff":     ["intensivist"],
        "min_beds":           4,
        "description":        "ICU requires ventilators, cardiac monitors, and an intensivist or senior physician.",
        "reference":          "ISCCM ICU Design Standards 2022",
    },
}

print(f"✅ Loaded {len(STANDARDS)} medical standards")

# COMMAND ----------

# ─── CELL 2: Rule-based Validation ───────────────────────────────────────────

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

def safe_int(val) -> Optional[int]:
    try:
        return max(0, int(float(val)))
    except Exception:
        return None

def validate_against_standards(hospital: dict) -> dict:
    """
    Rule-based cross-reference against STANDARDS.
    Returns structured validation report for one facility.
    """
    specialties = [s.lower() for s in safe_list(hospital.get("specialties"))]
    equipment   = [e.lower() for e in safe_list(hospital.get("equipment"))]
    staff_text  = " ".join(safe_list(hospital.get("staff"))).lower()
    beds        = safe_int(hospital.get("beds_total")) or 0
    fid         = str(hospital.get("id", ""))
    fname       = str(hospital.get("facility_name", ""))

    validation_results = []

    for standard_key, std in STANDARDS.items():
        # Check if this facility claims this specialty
        match = any(
            standard_key.replace("_", " ") in s or
            standard_key in s or
            s in standard_key
            for s in specialties
        )
        if not match:
            continue  # Facility doesn't claim this specialty

        issues:  List[str] = []
        passed:  List[str] = []

        # Equipment checks
        for req_eq in std.get("required_equipment", []):
            found = any(req_eq in eq for eq in equipment)
            if found:
                passed.append(f"equipment:{req_eq}")
            else:
                issues.append(f"Missing required equipment: {req_eq}")

        # Staff checks
        for req_staff in std.get("required_staff", []):
            found = req_staff in staff_text
            if found:
                passed.append(f"staff:{req_staff}")
            else:
                issues.append(f"Missing required staff: {req_staff}")

        # Bed count check
        min_beds = std.get("min_beds", 0)
        if min_beds > 0:
            if beds >= min_beds:
                passed.append(f"beds:{beds}>={min_beds}")
            else:
                issues.append(
                    f"Insufficient beds: has {beds}, "
                    f"minimum required {min_beds} for {standard_key}"
                )

        status = "VALID" if not issues else "FLAGGED"

        validation_results.append({
            "specialty":   standard_key,
            "status":      status,
            "issues":      issues,
            "passed":      passed,
            "standard":    std["description"],
            "reference":   std["reference"],
        })

    return {
        "facility_id":    fid,
        "facility_name":  fname,
        "validations":    validation_results,
        "overall_valid":  all(v["status"] == "VALID" for v in validation_results)
                          if validation_results else True,
        "flagged_count":  sum(1 for v in validation_results if v["status"] == "FLAGGED"),
        "validated_specs": len(validation_results),
    }

# COMMAND ----------

# ─── CELL 3: LLM-powered Reasoning for Flagged Records ───────────────────────

LLM_REASONING_PROMPT = """You are a medical compliance auditor reviewing Indian hospital data.

A hospital claims the following specialty but has compliance issues.

Hospital: {facility_name}
Specialty claimed: {specialty}
Standard requirement: {standard_desc}
Issues found: {issues}
Available equipment: {equipment}
Available staff: {staff}
Raw notes: {notes}

In 2-3 sentences:
1. State whether this compliance gap is likely a REAL issue or a DATA ENTRY problem
2. Explain what evidence (if any) suggests the facility may actually be compliant
3. Rate risk as HIGH / MEDIUM / LOW for patient safety

Respond in this exact format:
ASSESSMENT: [your 2-3 sentence analysis]
RISK_LEVEL: HIGH | MEDIUM | LOW
"""

def llm_validate_flagged(hospital: dict, validation_result: dict) -> str:
    """Use LLM to reason about a specific flagged validation."""
    try:
        prompt = LLM_REASONING_PROMPT.format(
            facility_name=hospital.get("facility_name", "Unknown"),
            specialty=validation_result["specialty"],
            standard_desc=validation_result["standard"],
            issues="; ".join(validation_result["issues"]),
            equipment=", ".join(safe_list(hospital.get("equipment", []))[:10]),
            staff=", ".join(safe_list(hospital.get("staff", []))[:5]),
            notes=str(hospital.get("raw_notes", ""))[:500],
        )

        response = llm_client.predict(
            endpoint=LLM_ENDPOINT,
            inputs={"messages": [{"role": "user", "content": prompt}]},
        )
        text = response["choices"][0]["message"]["content"].strip()

        # Extract structured fields
        assessment = ""
        risk_level = "UNKNOWN"
        for line in text.splitlines():
            if line.startswith("ASSESSMENT:"):
                assessment = line.replace("ASSESSMENT:", "").strip()
            elif line.startswith("RISK_LEVEL:"):
                raw_risk = line.replace("RISK_LEVEL:", "").strip().upper()
                if raw_risk in ("HIGH", "MEDIUM", "LOW"):
                    risk_level = raw_risk

        return json.dumps({
            "llm_assessment": assessment,
            "risk_level": risk_level,
            "raw_response": text[:500],
        })
    except Exception as ex:
        return json.dumps({"llm_assessment": "", "risk_level": "UNKNOWN", "error": str(ex)})

# COMMAND ----------

# ─── CELL 4: Run Validation on All Records ───────────────────────────────────

scored_df = spark.table("medmesh_catalog.medmesh.facilities_scored").toPandas()
print(f"✅ Loaded {len(scored_df):,} rows from facilities_scored")

ENABLE_LLM_REASONING = True     # Set False to skip LLM calls and go faster
LLM_BATCH_SIZE       = 50
LLM_SLEEP_SEC        = 1.0

all_results = []

with mlflow.start_run(run_name="medmesh_validator_agent") as run:
    mlflow.set_tag("component", "validator_agent")
    mlflow.set_tag("standards_version", "NMC_2023")

    total_flagged_specialties = 0
    total_validated           = 0
    high_risk_count           = 0
    llm_call_count            = 0

    for i, row in scored_df.iterrows():
        hospital = row.to_dict()
        report   = validate_against_standards(hospital)

        # LLM reasoning for flagged specialties only
        if ENABLE_LLM_REASONING and report["flagged_count"] > 0:
            for vr in report["validations"]:
                if vr["status"] == "FLAGGED":
                    llm_result = json.loads(llm_validate_flagged(hospital, vr))
                    vr["llm_assessment"] = llm_result.get("llm_assessment", "")
                    vr["risk_level"]     = llm_result.get("risk_level", "UNKNOWN")
                    if llm_result.get("risk_level") == "HIGH":
                        high_risk_count += 1
                    llm_call_count += 1

                    if llm_call_count % LLM_BATCH_SIZE == 0:
                        time.sleep(LLM_SLEEP_SEC)

        total_flagged_specialties += report["flagged_count"]
        total_validated           += report["validated_specs"]

        all_results.append({
            "facility_id":     report["facility_id"],
            "facility_name":   report["facility_name"],
            "district":        str(hospital.get("district", "")),
            "state":           str(hospital.get("state", "")),
            "trust_score":     float(hospital.get("trust_score", 0.5)),
            "overall_valid":   report["overall_valid"],
            "flagged_count":   report["flagged_count"],
            "validated_specs": report["validated_specs"],
            "validations_json": json.dumps(report["validations"]),
        })

        if (i + 1) % 500 == 0 or (i + 1) == len(scored_df):
            pct = ((i + 1) / len(scored_df)) * 100
            print(f"  [{i+1:>5}/{len(scored_df)}] {pct:.1f}%  "
                  f"flagged_specialties={total_flagged_specialties}  "
                  f"llm_calls={llm_call_count}")
            mlflow.log_metric("rows_validated",           i + 1)
            mlflow.log_metric("total_flagged_specialties", total_flagged_specialties)
            mlflow.log_metric("high_risk_count",           high_risk_count)

    mlflow.log_metric("total_validated_specialties", total_validated)
    mlflow.log_metric("fully_valid_facilities",
                      sum(1 for r in all_results if r["overall_valid"]))
    mlflow.log_metric("facilities_with_issues",
                      sum(1 for r in all_results if not r["overall_valid"]))
    mlflow.log_metric("total_llm_calls", llm_call_count)

    print(f"\n✅ Validation complete | Run ID: {run.info.run_id}")

# COMMAND ----------

# ─── CELL 5: Save Validation Results to Delta ─────────────────────────────────

results_df = pd.DataFrame(all_results)
spark_results = spark.createDataFrame(results_df)
spark_results.write.format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .saveAsTable("medmesh_catalog.medmesh.validation_results")

count = spark.table("medmesh_catalog.medmesh.validation_results").count()
print(f"✅ Saved {count:,} rows → medmesh_catalog.medmesh.validation_results")

# COMMAND ----------

# ─── CELL 6: Validation Summary Report ───────────────────────────────────────

valid_count   = sum(1 for r in all_results if r["overall_valid"])
flagged_count = sum(1 for r in all_results if not r["overall_valid"])
no_specs      = sum(1 for r in all_results if r["validated_specs"] == 0)

specialty_flag_dist: Dict[str, int] = {}
for r in all_results:
    for v in json.loads(r["validations_json"]):
        if v["status"] == "FLAGGED":
            key = v["specialty"]
            specialty_flag_dist[key] = specialty_flag_dist.get(key, 0) + 1

print("\n" + "=" * 60)
print("MEDMESH VALIDATOR AGENT — SUMMARY REPORT")
print("=" * 60)
print(f"Total facilities checked:        {len(all_results):>8,}")
print(f"Fully compliant:                 {valid_count:>8,}")
print(f"Has compliance issues:           {flagged_count:>8,}")
print(f"No tracked specialties:          {no_specs:>8,}")
print(f"High-risk LLM assessments:       {high_risk_count:>8,}")
print()
print("SPECIALTY FLAG DISTRIBUTION:")
for spec, cnt in sorted(specialty_flag_dist.items(), key=lambda x: -x[1]):
    print(f"  {spec:<30} {cnt:>5,} flagged")
print("=" * 60)
print("✅ NOTEBOOK 04 COMPLETE — Proceed to 05_gap_detector.ipynb")
