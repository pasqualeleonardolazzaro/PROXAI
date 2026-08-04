# PROXAI — PROvenance for eXplainable AI

PROXAI is a tool that combines **data provenance** and **model explainability** for machine-learning preprocessing pipelines. Through a unified **Streamlit web interface**, PROXAI lets you:

- **Capture provenance**: automatically track every DataFrame transformation, store the resulting graph in Neo4j, and explore it visually or via natural language.
- **Explain model behaviour**: compute SHAP feature importance, and identify the most influential training samples (proponents and opponents) through influence functions — with direct links back to the provenance graph.

---

> 📄 **Published Paper**
>
> Presented at the [**DEEM 2026**](https://deemworkshop.github.io/) workshop (Data Management for End-to-End Machine Learning), held in conjunction with [**ACM SIGMOD/PODS 2026**](https://2026.sigmod.org/) in Bengaluru, India.
>
> 🔗 **[Read the paper on ACM Digital Library](https://dl.acm.org/doi/10.1145/3807899.3808688)**

---

## Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
  - [Groq API Key](#groq-api-key)
  - [Neo4j (Docker)](#neo4j-docker)
- [How to Run](#how-to-run)
- [Application Sections](#application-sections)
  - [Provenance Analysis](#1-provenance-analysis)
  - [Graph Chat](#2-graph-chat)
  - [Provenance Explorer](#3-provenance-explorer)
  - [Global Analysis](#4-global-analysis)
  - [Local Analysis](#5-local-analysis)
- [Datasets & Pipelines](#datasets--pipelines)
- [Additional Resources](#additional-resources)

---

## Features

### Provenance

| Feature | Description |
|---|---|
| **Automatic Provenance Tracking** | Captures before/after DataFrame snapshots for every preprocessing operation at four configurable granularity levels. |
| **LLM-Powered Pipeline Standardisation** | Uses Groq (Llama 3.3 70B) to standardise user pipeline code and automatically describe each preprocessing activity. |
| **Neo4j Provenance Graph** | Activities, entities, columns, and derivations stored as a W3C PROV–inspired knowledge graph in Neo4j. |
| **RAG-Based Graph Chat** | Ask natural-language questions about the provenance graph — backed by dual FAISS indexes (semantic MiniLM embeddings + Node2Vec structural embeddings) and LLM-generated Cypher queries. |

### Explainability

| Feature | Description |
|---|---|
| **SHAP Feature Importance** | Global feature importance via SHAP on trained TensorFlow/Keras models, with direct links to the corresponding columns in the provenance graph. |
| **Influence Functions (Global)** | Identify the most influential training samples across the entire test set using FirstOrder or TracIn methods. Results show proponents (positive influence) and opponents (negative influence) with clickable links to find each data point in the provenance graph. |
| **Influence Functions (Local)** | Select a specific test prediction (correct or misclassified), then compute per-sample influence scores to discover which training points most affected that individual prediction. |
| **Graph-Linked Results** | Every influential sample and important feature includes a direct link to open a Cypher query in the Neo4j Browser, bridging explainability back to provenance. |

---

## Project Structure

```
PROXAI/
├── streamlit_app.py          # Streamlit GUI — the single entry point for the application
├── prolit_run.py              # Provenance capture engine (invoked by the GUI)
├── KEY.py                     # Groq API key (user-created, git-ignored)
├── requirements.txt           # Python dependencies
│
├── LLM/                       # LLM integration (pipeline standardisation, activity descriptions)
├── graph/                     # Neo4j connector, provenance graph data structures
├── tracking/                  # ProvenanceTracker — captures before/after DataFrame changes
├── rag_system/                # RAG pipeline (FAISS indexes, embeddings, LLM routing)
├── influenciae/               # Influence functions (FirstOrder, TracIn) — global & local
│
├── datasets/                  # Sample datasets (car, census, compas, german, mushrooms, titanic…)
├── pipelines/                 # Sample preprocessing pipelines
├── trained_models/            # Pre-trained Keras/TF model checkpoints
├── neo4j/                     # docker-compose.yml for Neo4j
│
├── run_shap.py / run_shap2.py # SHAP analysis scripts (invoked by the GUI)
├── backend_metrics.py         # Model evaluation & prediction (invoked by the GUI)
├── extracted_code.py          # Standardised pipeline code (auto-generated or manually edited)
├── extracted_code_llm.py      # LLM-generated backup of extracted_code.py
│
├── NaturalLanguageGraphExploitation/   # Notebooks: Node2Vec + Text2Cypher experiments
├── Why+Narratives/            # Why-provenance narrative generation
└── demo/                      # Demo notebooks
```

---

## Prerequisites

- **Python 3.10+**
- **Docker** (for Neo4j)
- A **Groq** account with an API key ([console.groq.com/keys](https://console.groq.com/keys))

---

## Installation

1. **Clone the repository**:

   ```bash
   git clone https://github.com/pasqualeleonardolazzaro/PROXAI.git
   cd PROXAI
   ```

2. **Create and activate a virtual environment** (recommended):

   On macOS / Linux:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

   On Windows:
   ```bash
   python -m venv venv
   .\venv\Scripts\activate
   ```

3. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

   > **Note:** The influence-functions module (`influenciae/`) uses a separate virtual environment that is created automatically on first use.

---

## Configuration

### Groq API Key

1. Create an account and generate an API key at [console.groq.com/keys](https://console.groq.com/keys).
2. Create (or edit) the file **`KEY.py`** in the project root:

   ```python
   MY_KEY = "YOUR_GROQ_API_KEY"
   ```

### Neo4j (Docker)

PROXAI stores provenance graphs in Neo4j. Start it with Docker Compose:

```bash
cd neo4j
docker compose up -d
```

To stop Neo4j:
```bash
cd neo4j
docker compose down -v
```

#### Neo4j Web Interface

Open [http://localhost:7474/browser/](http://localhost:7474/browser/) in your browser.

| Field | Value |
|---|---|
| **User** | `neo4j` |
| **Password** | `adminadmin` |

---

## How to Run

Once the installation and configuration are complete, launch the application with:

```bash
streamlit run streamlit_app.py
```

The app opens automatically at [http://localhost:8501](http://localhost:8501). If the browser does not open, navigate to that URL manually.

> **Important:** Make sure Neo4j is running before using the application (see [Neo4j (Docker)](#neo4j-docker)).

---

## Application Sections

The sidebar provides five sections:

### 1. Provenance Analysis

Select a **dataset** and a **pipeline**, choose the **granularity level**, and run the provenance capture engine. The tool:

1. Uses an LLM to standardise the pipeline code and describe each preprocessing activity.
2. Runs the pipeline while tracking every DataFrame transformation.
3. Builds the provenance graph in Neo4j.

An **advanced editor** lets you inspect and modify `extracted_code.py` before execution. You can also restore the LLM-generated version at any time.

#### Granularity Levels

| Level | Name | Description |
|---|---|---|
| Sketch | Sketch | High-level activity-entity graph only. |
| Only Columns | Only Columns | Column-level view only (no entity nodes). |
| Detailed | Derivation | Entities + derivation relationships between activities. |
| Full | Full | Entities + columns + derivations at both entity and column level. |

### 2. Graph Chat

Ask questions in **natural language** about the provenance graph using a RAG-based chatbot. The system:

- Classifies your question and routes it to either an **Analytic route** (LLM-generated Cypher queries) or a **Search route** (vector search + structural expansion).
- Uses dual FAISS indexes: semantic embeddings (MiniLM) and structural embeddings (Node2Vec from Neo4j GDS).
- On first use, click **"Load graph"** to build the indexes.

### 3. Provenance Explorer

Opens the **Neo4j Browser** directly so you can explore and query the provenance graph with Cypher.

### 4. Global Analysis

Evaluate model behaviour at a **global level**. This section has two sub-areas:

- **Feature Analysis (SHAP)**: compute SHAP feature importance on a trained model. Results show the most important features as a table (with clickable links to the corresponding columns in the provenance graph) and a SHAP summary plot.
- **Training Data Influence**: select an influence method (FirstOrder or TracIn) to compute global influence scores. Results show:
  - **Proponents** — training examples that contributed most positively.
  - **Opponents** — training examples with strong negative influence (potential mislabelled or poisoning candidates).
  - Each row includes a **"Find in Graph"** link to locate the data point in Neo4j.

### 5. Local Analysis

Inspect **individual predictions**:

1. Select a dataset, pipeline, and trained model, then click **"Model Prediction Overview"** to run inference on the test set.
2. For classification tasks, filter by correct/incorrect predictions; for regression, filter by absolute error.
3. **Select a specific row** in the table to analyze.
4. Choose a local influence method (FirstOrder or TracIn) and compute influence scores for that sample.
5. View the **most influential training points** for the selected prediction, each with a clickable link to find the corresponding entity in the provenance graph.

---

## Datasets & Pipelines

PROXAI ships with several sample datasets and matching pipelines:

| Dataset | Pipeline |
|---|---|
| `datasets/car_data.csv` | `pipelines/car_pipeline.py` |
| `datasets/census.csv` | `pipelines/census_pipeline.py` |
| `datasets/compas.csv` | `pipelines/compas_pipeline.py` |
| `datasets/german.csv` | `pipelines/german_pipeline.py` |
| `datasets/mushrooms.csv` | `pipelines/mushrooms_pipeline.py` |
| `datasets/titanic.csv` | `pipelines/titanic_pipeline.py` |

You can add your own dataset (CSV) and pipeline (Python script exporting a `run_pipeline` function) to the respective folders.

---

## Additional Resources

| Resource | Description |
|---|---|
| [`NaturalLanguageGraphExploitation/`](NaturalLanguageGraphExploitation) | Notebooks exploring Node2Vec embeddings and Text2Cypher approaches for graph querying. |
| [`Why+Narratives/`](Why+Narratives) | Why-provenance narrative generation — traces a column/entity back through the graph and generates natural-language explanations. |
| [`LLM/`](LLM) | LLM prompt templates for pipeline standardisation and activity description. |
| [`rag_system/`](rag_system) | Full RAG pipeline implementation (FAISS indexing, retrieval routing, answer generation). |
