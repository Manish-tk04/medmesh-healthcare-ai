# MEDMESH: Agentic Healthcare Intelligence System

**Problem:** Millions of people live in "Medical Deserts" without access to critical care, and existing hospital data is often unverified or inaccurate.
**Solution:** MEDMESH is an AI-powered platform that analyzes facility data, verifies trust scores using LLMs, and maps regional healthcare gaps.

## Live Demo
👉 [Insert your GitHub Pages Live URL here]

## How We Built It
* **Data Engineering:** Processed 10,000 hospital records using Databricks PySpark.
* **Vector Search:** Computed local semantic embeddings using `sentence-transformers` (BAAI/bge-large-en-v1.5) on Databricks clusters.
* **LLM Validator:** Used Generative AI to cross-reference facility claims against medical standards and assign Trust Scores.
* **MLOps:** Tracked gap analysis and severity scoring using MLflow.
* **Frontend:** Interactive CartoDB map rendering 10,000 data points with zero lag.

## Note to Judges
The backend pipeline was built to scale on Databricks. For this demo, the final processed JSON output (10,000 vectorized and LLM-validated rows) is hosted statically to ensure a lightning-fast, zero-latency user experience.
