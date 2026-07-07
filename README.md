# Multi-View AI Framework for Electricity Theft Detection

An **AI-powered smart-grid analytics platform** for detecting electricity theft using synthetic smart meter data, graph neural networks, transformer energy balance analysis, behavioral intelligence, explainable AI, and a professional Streamlit monitoring dashboard.

---

## Architecture

```mermaid
flowchart TB
    subgraph Data
        GEN[generate_dataset.py]
        CSV[(smart_meter_data.csv)]
        GEN --> CSV
    end

    subgraph Detection_Layers
        IF[anomaly_detection.py<br/>Isolation Forest]
        GNN[gnn_detection.py<br/>GCN Autoencoder]
        TX[transformer_analysis.py<br/>NTL / Energy Balance]
        BEH[behavioral_pattern_engine.py<br/>Stealth Pattern AI]
    end

    subgraph Intelligence
        FUSION[risk_fusion.py<br/>Multi-View Fusion]
        XAI[explainability.py]
        CLU[theft_cluster_detection.py<br/>Theft Ring Clusters]
    end

    subgraph UI
        DASH[dashboard/Home.py<br/>Streamlit + Plotly + PyVis]
    end

    CSV --> IF & GNN & TX & BEH
    IF & GNN & TX & BEH --> FUSION
    FUSION --> XAI & CLU
    FUSION --> DASH
    CLU --> DASH
```

---

## Features

| Module | Description |
|--------|-------------|
| **Synthetic Dataset** | 1000 meters × 30 days (~30k rows), 3 balanced areas, 25 feeders (even TX assignment), skewed residential > commercial > industrial, ATHI |
| **Isolation Forest** | Unsupervised meter-day anomaly detection |
| **GNN Autoencoder** | Topology-aware reconstruction-error scoring |
| **Transformer Analysis** | Simulated input energy, NTL index, risk levels |
| **Behavioral Engine** | Drift, night-shift, stability, neighbor consistency |
| **Risk Fusion** | Weighted multi-view final risk score |
| **Explainability** | Human-readable top-3 reasons per meter |
| **Theft Clusters** | Coordinated suspicious neighborhood groups |
| **Dashboard** | 5-page dark-theme monitoring UI |

---

## Project Structure

```
power_theft_detection/
├── data/                          # Generated analytics outputs
├── dashboard/
│   ├── Home.py                       # Main Streamlit entry
│   ├── screen_modules/             # Shared render() functions for pages
│   ├── pages/                      # Overview, Network, Area/TX, Meter, Live
│   ├── components/                # Graph visualizations
│   └── utils/                     # Data loader, theme
├── notebooks/exploration.ipynb
├── src/
│   ├── generate_dataset.py
│   ├── anomaly_detection.py
│   ├── model_experiments.py
│   ├── gnn_detection.py
│   ├── transformer_analysis.py
│   ├── behavioral_pattern_engine.py
│   ├── risk_fusion.py
│   ├── explainability.py
│   ├── theft_cluster_detection.py
│   └── run_pipeline.py
├── requirements.txt
└── README.md
```

---

## Installation

```bash
cd power_theft_detection
python -m venv .venv

# Windows
.venv\Scripts\activate

pip install -r requirements.txt
```

For PyTorch Geometric, follow [official install instructions](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html) for your CUDA/CPU setup if the default pip install fails.

---

## Run the Full Pipeline

From the project root:

```bash
python -m src.run_pipeline
```

This executes:

1. Dataset generation  
2. Isolation Forest detection  
3. Classical ML experiments + K-Means/PCA  
4. GNN detection  
5. Transformer energy analysis  
6. Behavioral pattern engine  
7. Multi-view risk fusion  
8. Explainability + theft cluster detection  

Skip GNN if PyTorch Geometric is unavailable:

```bash
python -m src.run_pipeline --skip-gnn
```

---

## Launch the Dashboard

```bash
streamlit run dashboard/Home.py
```

### Dashboard Pages

1. **System Overview** — KPIs, risk distribution, critical meters  
2. **Network View** — Plotly + PyVis interactive topology, theft clusters  
3. **Area & Transformer** — ATHI heatmaps, NTL bar charts  
4. **Meter Investigation** — timelines, gauge, radar, AI explanations  
5. **Live Simulation** — auto-refresh streaming alerts  

---

## Detection Methods

### Isolation Forest

Tree-based unsupervised model isolating anomalous consumption readings using daily/night usage, ATHI, and customer profile features.

### Graph Neural Network (GCN Autoencoder)

Meters are nodes connected by shared transformer/area. Reconstruction error captures topology-aware anomalies invisible to single-meter models.

### Transformer Energy Balance

```
Observed Loss = Input Energy − Σ Meter Consumption
NTL Index     = Observed Loss / Input Energy
```

Risk: **LOW** | **MEDIUM** | **HIGH**

### Behavioral Intelligence (Novelty)

Detects **gradual theft** and **stealth manipulation** via stability, drift, night/day shifts, and neighbor consistency.

### Multi-View Fusion

```
FinalRisk = 0.25·IF + 0.25·GNN + 0.20·ATHI + 0.15·TX_NTL + 0.15·Behavioral
```

Risk levels: **LOW** | **MEDIUM** | **HIGH** | **CRITICAL**

### Theft Ring Clusters

Connected components of high-risk meters on the grid graph — identifies **coordinated theft rings**.

---

## Output Files

| File | Description |
|------|-------------|
| `transformer_risk_summary.csv` | Per-transformer NTL analysis |
| `behavioral_risk_scores.csv` | Per-meter behavioral scores |
| `final_meter_risk.csv` | Unified fusion risk |
| `explainability_results.csv` | AI explanations |
| `theft_clusters.csv` | Suspicious meter clusters |

---

## Dashboard Screenshots

> Add screenshots after running the dashboard:
> `streamlit run dashboard/Home.py`

Place captures in `dashboard/assets/screenshots/` for documentation.

---

## Future Scope

- Real AMI / utility dataset integration  
- Real-time Kafka / MQTT ingestion  
- SHAP deep integration with trained classifiers  
- Geographic map overlay (Folium / Mapbox)  
- Mobile alert notifications  
- MLOps deployment (FastAPI + Docker)  

---

## License & Academic Use

BTech CSE (AI-ML) research prototype — synthetic data for demonstration and experimentation.
