# Databricks notebook source
# MAGIC %md
# MAGIC # MEDMESH — Notebook 03: Mosaic AI Vector Search
# MAGIC **Role:** Create the semantic search index over all hospital records.
# MAGIC Teammate 2 (Agent) and Teammate 3 (UI) both rely on `search_facilities()`.

# COMMAND ----------

# MAGIC %pip install databricks-sdk databricks-vectorsearch
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

import time
import json
import mlflow
from pyspark.sql import SparkSession
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.vectorsearch import (
    EndpointType,
    VectorIndexType,
    DeltaSyncVectorIndexSpecRequest,
    EmbeddingSourceColumn,
    PipelineType,
)

spark = SparkSession.builder.getOrCreate()
spark.sql("USE CATALOG medmesh_catalog")
spark.sql("USE SCHEMA medmesh")

w = WorkspaceClient()
print("✅ WorkspaceClient initialised")
print(f"   Host: {w.config.host}")

# COMMAND ----------

# ─── CELL 1: Verify Source Table ─────────────────────────────────────────────

count = spark.table("medmesh_catalog.medmesh.facilities_scored").count()
print(f"✅ Source table has {count:,} rows")

# Confirm embedding_text is populated
null_emb = spark.table("medmesh_catalog.medmesh.facilities_scored") \
    .filter("embedding_text IS NULL OR LENGTH(embedding_text) < 10").count()
print(f"   Rows with missing embedding_text: {null_emb}")

if null_emb > 0:
    print("⚠️  Rebuilding embedding_text for missing rows…")
    spark.sql("""
        UPDATE medmesh_catalog.medmesh.facilities_scored
        SET embedding_text = CONCAT_WS(' | ',
            CONCAT('Facility: ', COALESCE(facility_name, '')),
            CONCAT('Location: ', COALESCE(district, ''), ', ', COALESCE(state, '')),
            CONCAT('Type: ', COALESCE(facility_type, '')),
            CONCAT('Notes: ', LEFT(COALESCE(raw_notes, ''), 300))
        )
        WHERE embedding_text IS NULL OR LENGTH(embedding_text) < 10
    """)
    print("✅ embedding_text repaired")

# COMMAND ----------

# ─── CELL 2: Enable Change Data Feed (required for Delta Sync index) ──────────

spark.sql("""
    ALTER TABLE medmesh_catalog.medmesh.facilities_scored
    SET TBLPROPERTIES (delta.enableChangeDataFeed = true)
""")
print("✅ Change Data Feed enabled on facilities_scored")

# COMMAND ----------

# ─── CELL 3: Create Vector Search Endpoint ───────────────────────────────────

ENDPOINT_NAME = "medmesh-vs-endpoint"

def wait_for_endpoint(endpoint_name: str, timeout_sec: int = 600):
    """Poll until endpoint is ONLINE or timeout."""
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        ep = w.vector_search_endpoints.get_endpoint(endpoint_name)
        status = str(ep.endpoint_status.state) if ep.endpoint_status else "UNKNOWN"
        print(f"  Endpoint state: {status}")
        if "ONLINE" in status.upper():
            return True
        if "FAILED" in status.upper():
            raise RuntimeError(f"Endpoint failed: {ep.endpoint_status}")
        time.sleep(15)
    raise TimeoutError(f"Endpoint not ready after {timeout_sec}s")

try:
    existing = w.vector_search_endpoints.get_endpoint(ENDPOINT_NAME)
    print(f"📌 Endpoint '{ENDPOINT_NAME}' already exists — skipping creation")
except Exception:
    print(f"🔧 Creating endpoint '{ENDPOINT_NAME}'…")
    w.vector_search_endpoints.create_endpoint(
        name=ENDPOINT_NAME,
        endpoint_type=EndpointType.STANDARD,
    )

print("⏳ Waiting for endpoint to be ONLINE…")
wait_for_endpoint(ENDPOINT_NAME)
print("✅ Vector Search endpoint is ONLINE")

# COMMAND ----------

# ─── CELL 4: Create Vector Search Index ──────────────────────────────────────

INDEX_NAME        = "medmesh_catalog.medmesh.facilities_vs_index"
SOURCE_TABLE      = "medmesh_catalog.medmesh.facilities_scored"
EMBEDDING_MODEL   = "databricks-bge-large-en"   # Free built-in embedding model
EMBEDDING_COLUMN  = "embedding_text"
PRIMARY_KEY       = "id"

def wait_for_index(index_name: str, timeout_sec: int = 900):
    """Poll until index is ONLINE."""
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        idx = w.vector_search_indexes.get_index(index_name)
        status = str(idx.status.ready) if idx.status else "unknown"
        detail = idx.status.message if idx.status and idx.status.message else ""
        print(f"  Index ready={status}  {detail[:80]}")
        if str(status).upper() == "TRUE":
            return True
        time.sleep(20)
    raise TimeoutError(f"Index not ready after {timeout_sec}s")

try:
    existing_idx = w.vector_search_indexes.get_index(INDEX_NAME)
    print(f"📌 Index '{INDEX_NAME}' already exists")
    # Trigger a sync to pick up any new rows
    w.vector_search_indexes.sync_index(INDEX_NAME)
    print("🔄 Sync triggered")
except Exception:
    print(f"🔧 Creating vector search index '{INDEX_NAME}'…")
    w.vector_search_indexes.create_index(
        name=INDEX_NAME,
        endpoint_name=ENDPOINT_NAME,
        primary_key=PRIMARY_KEY,
        index_type=VectorIndexType.DELTA_SYNC,
        delta_sync_index_spec=DeltaSyncVectorIndexSpecRequest(
            source_table=SOURCE_TABLE,
            embedding_source_columns=[
                EmbeddingSourceColumn(
                    name=EMBEDDING_COLUMN,
                    embedding_model_endpoint_name=EMBEDDING_MODEL,
                )
            ],
            pipeline_type=PipelineType.TRIGGERED,
        ),
    )

print("⏳ Waiting for index to be ready…")
wait_for_index(INDEX_NAME)
print("✅ Vector Search index is ONLINE and synced")

# COMMAND ----------

# ─── CELL 5: Core Search Function — This is the shared API ───────────────────

SEARCH_COLUMNS = [
    "id", "facility_name", "district", "state", "pin_code",
    "lat", "lon", "facility_type", "specialties", "equipment",
    "staff", "beds_total", "icu_beds", "has_24x7",
    "trust_score", "trust_flags", "trust_citations",
    "embedding_text",
]


def search_facilities(
    query: str,
    num_results: int = 10,
    min_trust_score: float = 0.0,
    state_filter: str = None,
    facility_type_filter: str = None,
    has_24x7_only: bool = False,
) -> list:
    """
    Semantic search over all MEDMESH hospital records.

    Args:
        query:                 Free-text query (e.g. "dialysis rural Bihar")
        num_results:           Max results to return (default 10)
        min_trust_score:       Minimum trust score 0.0–1.0
        state_filter:          Filter by state name (exact match)
        facility_type_filter:  "government" | "private" | "trust" | "unknown"
        has_24x7_only:         If True, return only 24x7 facilities

    Returns:
        List of dicts, each containing all SEARCH_COLUMNS fields.
    """
    filters = []
    if min_trust_score > 0:
        filters.append({"key": "trust_score", "value": min_trust_score, "comparison": "GREATER_THAN_OR_EQUAL_TO"})
    if state_filter:
        filters.append({"key": "state", "value": state_filter, "comparison": "EQUAL_TO"})
    if facility_type_filter:
        filters.append({"key": "facility_type", "value": facility_type_filter, "comparison": "EQUAL_TO"})
    if has_24x7_only:
        filters.append({"key": "has_24x7", "value": True, "comparison": "EQUAL_TO"})

    filter_json = json.dumps({"AND": filters}) if filters else None

    try:
        results = w.vector_search_indexes.query_index(
            index_name=INDEX_NAME,
            columns=SEARCH_COLUMNS,
            query_text=query,
            num_results=num_results,
            filters_json=filter_json,
        )
        data_array = results.result.data_array or []
        return [
            dict(zip(SEARCH_COLUMNS, row))
            for row in data_array
        ]
    except Exception as e:
        print(f"⚠️  search_facilities error: {e}")
        return []


def get_facility_by_id(facility_id: str) -> dict:
    """Retrieve a single facility record by its ID."""
    results = w.vector_search_indexes.query_index(
        index_name=INDEX_NAME,
        columns=SEARCH_COLUMNS,
        query_text=facility_id,   # ID will rank highest for exact match
        num_results=20,
        filters_json=json.dumps({"AND": [{"key": "id", "value": facility_id, "comparison": "EQUAL_TO"}]}),
    )
    rows = results.result.data_array or []
    if rows:
        return dict(zip(SEARCH_COLUMNS, rows[0]))
    return {}


print("✅ search_facilities() and get_facility_by_id() defined")

# COMMAND ----------

# ─── CELL 6: Integration Tests ───────────────────────────────────────────────

TEST_QUERIES = [
    ("emergency dialysis rural Bihar",          {"min_trust_score": 0.5}),
    ("NICU neonatal intensive care Rajasthan",  {"facility_type_filter": "government"}),
    ("cardiac surgery Mumbai private hospital", {"min_trust_score": 0.6}),
    ("maternity ward 24x7 UP",                  {"has_24x7_only": True}),
    ("cancer oncology treatment centre",        {}),
]

print("\n" + "=" * 65)
print("MEDMESH VECTOR SEARCH — INTEGRATION TESTS")
print("=" * 65)

with mlflow.start_run(run_name="vector_search_tests"):
    for i, (q, kwargs) in enumerate(TEST_QUERIES, 1):
        results = search_facilities(q, num_results=3, **kwargs)
        print(f"\n[{i}] Query: {q!r}")
        if kwargs:
            print(f"     Filters: {kwargs}")
        if results:
            for r in results:
                name  = r.get("facility_name", "N/A")[:45]
                dist  = r.get("district",      "N/A")
                state = r.get("state",         "N/A")
                ts    = r.get("trust_score",    0)
                print(f"     → {name:<45} [{dist}, {state}]  trust={ts:.2f}")
        else:
            print("     ⚠️  No results returned")

        mlflow.log_metric(f"test_{i}_result_count", len(results))

print("\n" + "=" * 65)
print("✅ NOTEBOOK 03 COMPLETE — Vector Search is live")
print("   Import search_facilities via: %run ./03_vector_search_setup")
print("=" * 65)
