# SAP MM · Inventory & Procurement Analytics (Streamlit)

An **SAP Materials Management (MM)** analytics cockpit: the inventory and procurement dashboard you would
normally build as an SAP Analytics Cloud (SAC) story, rebuilt in **Streamlit + Plotly**, with three
**trained machine-learning models** on top.

It runs on a realistic synthetic dataset that uses **real SAP table and field names** (MARA, MARD, MBEW,
MSEG, EKKO, EKPO, EKET, EKBE, RBKP, RSEG, LFA1 …). A real SE16N / CDS / OData extract in the same layout
can replace it without code changes.

![Overview](docs/screenshots/01_overview.png)
<img width="1080" height="1350" alt="slide_01" src="https://github.com/user-attachments/assets/467c0710-94f1-41c3-be63-d04d74b358da" />

<img width="1080" height="1350" alt="slide_02" src="https://github.com/user-attachments/assets/b4cc4296-5725-4fdb-8728-016ea61f6660" />

<img width="1080" height="1350" alt="slide_03" src="https://github.com/user-attachments/assets/0a23336e-1145-4ac0-93dd-67c5b53e4805" />

<img width="1080" height="1350" alt="slide_04" src="https://github.com/user-attachments/assets/3b4ce1a6-c35b-4039-bf1a-743c221fd538" />

<img width="1080" height="1350" alt="slide_09" src="https://github.com/user-attachments/assets/968440e4-3098-4686-9e32-0d25cd54e639" />


<img width="1080" height="1350" alt="slide_12" src="https://github.com/user-attachments/assets/e009b4c9-c448-4a24-8c52-b64df6a83b31" />



[SupplyLens_carousel.pdf](https://github.com/user-attachments/files/35566672/SupplyLens_carousel.pdf)

---

## What's inside

| Page | What it answers | Key visuals |
|---|---|---|
| **Executive overview** | How healthy are inventory and procurement today? | 5 KPI tiles with trends (stock value, slow-moving %, vendor OTD %, open PO value, GR/IR balance) · stock by plant & storage location · ABC Pareto · PO spend by vendor · blocked-invoice aging · ML action items |
| **Inventory** | Where is the money tied up, and what isn't moving? | Stock-type split · plant → material-group treemap coloured by slow-moving share · 12-month stock trend (MB5B-style roll-back) · days-since-last-issue buckets · ABC Pareto · ABC×XYZ matrix · slow-mover worklist |
| **Procurement & vendors** | Who do we buy from, and do they deliver on time? | Monthly spend · OTD trend vs 90% target · spend by vendor / material group · delay distribution · open PO by due status · vendor performance map · vendor scorecard |
| **Invoices & GR/IR** | What's blocked for payment, and what's stuck in GR/IR? | Blocked invoices by age × reason · vendor aging table · blocked worklist · GR/IR diverging aging · GR/IR trend · GR/IR by vendor |
| **Demand forecast & reorder** (ML) | What will we consume, and what must we order now? | Model vs naive baselines · per-material forecast with 80% interval · forecast-driven reorder list |
| **Late-delivery risk** (ML) | Which open POs will arrive late? | Feature importance · calibration curve · risk-weighted value by vendor · ranked open-PO list |
| **PO price anomalies** (ML) | Which PO prices look wrong? | Every PO line vs material median, anomalies highlighted · flagged-line worklist |
| **SAP data model** | How is it built? | Join diagram · table catalogue · KPI formulas · table explorer · regenerate / retrain buttons |

Global sidebar filters apply to every page: plant, material type, material group, period, slow-moving
threshold (90/180/270/365 days) and on-time tolerance.

---

## Quick start

**Windows (one click):** double-click `run.bat`. It creates a virtual environment on first run, installs
the dependencies and opens the dashboard.

**Any OS:**

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501. If `data/raw` or `models/` is empty, the app generates the data (~10 s) and
trains the models (~15 s) on first launch. After that it's instant.

Other commands:

```bash
python scripts/generate_data.py --as-of 2026-11-29 --seed 42   # regenerate SAP tables
python scripts/train_models.py                                 # retrain all models
python -m pytest -q tests                                      # 13 tests: data integrity, KPIs, ML
docker build -t sap-mm-dashboard . && docker run -p 8501:8501 sap-mm-dashboard
```

---

## Project structure

```
sap-mm-dashboard/
├── app.py                      # entry point: page config, theme, navigation, sidebar filters
├── views/                      # one file per page (st.navigation)
│   ├── overview.py             inventory.py      procurement.py     invoices.py
│   ├── ml_forecast.py          ml_delivery_risk.py                  ml_price_anomaly.py
│   └── data_model.py
├── src/
│   ├── config.py               # org structure, business rules, colour palette
│   ├── data/
│   │   ├── generator.py        # synthetic SAP MM tables (seeded, realistic behaviour)
│   │   └── loader.py           # reads CSVs, builds the analytic model (the "SAC model")
│   ├── analytics/              # pure-pandas KPI logic (unit-tested)
│   │   ├── filters.py          inventory.py      procurement.py     invoices.py
│   ├── ml/
│   │   ├── forecast.py         # global gradient-boosted demand forecast + reorder points
│   │   ├── delivery_risk.py    # late-delivery classifier (leakage-free features)
│   │   ├── price_anomaly.py    # Isolation Forest on PO prices
│   │   └── train.py            # trains everything, writes models/ and data/processed/
│   └── ui/
│       ├── theme.py            # Plotly template, CSS, INR formatting (₹ Cr / ₹ L)
│       ├── components.py       # KPI tiles, sparklines, meters, chart cards
│       ├── charts.py           # every chart builder
│       └── state.py            # caching, sidebar filters
├── data/raw/                   # SAP-format CSVs (MARA.csv, EKPO.csv …)
├── data/processed/             # model outputs (forecasts, risk scores, anomalies)
├── models/                     # *.joblib + metrics.json
├── scripts/                    # CLI wrappers: generate_data.py, train_models.py
├── tests/                      # pytest suite
├── docs/screenshots/
├── .streamlit/config.toml      # dark theme
├── requirements.txt  Dockerfile  Makefile  run.bat
```

**Tech stack:** Python 3.10+, Streamlit (multipage `st.navigation`), Plotly, pandas, NumPy,
scikit-learn (HistGradientBoosting, IsolationForest), joblib, pytest, Docker.

---

## The data

`src/data/generator.py` builds a fictional mid-size pump & valve manufacturer: **Bharat Precision
Engineering Ltd**, company code 1000, 4 plants (Mumbai, Pune, Chennai, Bengaluru), 4 storage locations,
600 materials across 15 material groups, 48 vendors (40 domestic, 8 importers), and 24 months of history.

| Table | Rows (seed 42) | Content |
|---|---:|---|
| MARA / MAKT / MARC / MBEW | 600 / 600 / 1,032 / 1,032 | Material master, descriptions, plant data, valuation (S / V price control) |
| MARD | 1,032 | Unrestricted (LABST), quality inspection (INSME) and blocked (SPEME) stock |
| MSEG | ~67,000 | Goods receipts (101) and goods issues (261 to order, 201 to cost centre, 601 delivery) |
| EKKO / EKPO / EKET | ~10,000 / ~17,000 / ~17,000 | Purchase orders, items and delivery dates |
| EKBE | ~36,000 | PO history: GR (VGABE 1) and IR (VGABE 2) |
| RBKP / RSEG | ~17,000 / ~18,000 | MIRO invoices, payment block (ZLSPR), blocking reasons (SPGRG / SPGRM / SPGRQ) |

Patterns built into the data so that the dashboards and models have something real to find:

* Pareto-shaped consumption (natural ABC), with stable, erratic and lumpy demand (XYZ)
* Phase-outs that leave real slow-moving and dead stock
* Summer pump-season peak, Diwali dip, fiscal-year-end push
* Vendor-specific reliability that drifts over time, monsoon delays (Jul–Sep) for domestic vendors,
  Chinese-New-Year delays for CN imports, a large-order effect
* Invoice price and quantity variances that trigger payment blocks; invoices posted before GR;
  un-invoiced GRs, giving a realistic GR/IR tail
* ~0.6% PO price keying errors (×10 unit slips, off-contract prices)

### Using real SAP data

Export the same tables (SE16N, a CDS view, or SAC/Datasphere) as CSVs with SAP field names into
`data/raw/`, add a `_META.csv` with `KEY,VALUE` / `AS_OF,<yyyy-mm-dd>`, and run
`python scripts/train_models.py`. Only the columns listed in `src/data/loader.py` are required.

---

## KPI definitions

| KPI | Formula | Source |
|---|---|---|
| Total stock value | Σ (LABST + INSME + SPEME) × price | MARD, MBEW (VPRSV S → STPRS, V → VERPR) ÷ PEINH |
| Slow-moving % | Value with no goods issue in N days ÷ total stock value | MSEG BWART 261/201/601 |
| Vendor on-time delivery % | Due lines with first GR ≤ EINDT + tolerance ÷ due lines (unreceived = late) | EKET, EKBE |
| Open PO value | Σ (PO qty − GR qty) × net price, excluding completed or deleted items | EKPO, EKBE |
| GR/IR balance | Σ GR value − Σ IR value per PO item | EKBE |
| ABC / XYZ | Cumulative 12-month consumption value 80 / 95 % · CV of monthly qty 0.5 / 1.0 | MSEG |
| Blocked invoice aging | Days since invoice date where ZLSPR ≠ '' · buckets 0-30 / 31-60 / 61-90 / >90 | RBKP, RSEG |

---

## Machine learning

| Model | Approach | Validation (seed 42) |
|---|---|---|
| **Demand forecast** | One *global* HistGradientBoosting model across 1,000+ material-plant series on scaled lag, rolling and seasonality features. Four heads: median (point forecast), mean (reorder quantities), P10 / P90 (80% interval). Value-weighted training, recursive 4-month horizon. | Value-weighted WAPE **48.7%** vs 62.6% for the best naive baseline (22% lower error) on a 3-month holdout; 88% interval coverage |
| **Reorder points** | ROP = forecast daily demand × lead time + z₀.₉₅ × σ × √(LT/30), with σ from the forecast interval and lead time from PO history. Compared with unrestricted stock + open PO qty. | Flags *Critical – expedite* / *Reorder now* |
| **Late-delivery risk** | HistGradientBoosting classifier. Vendor track record is computed only from deliveries completed *before* the PO date (no leakage). Also uses lead time, season, order size, country and material group. Time-based train / test split. | ROC AUC **0.70**, precision 51% in the top-20% risk band vs a 29% base rate; well calibrated |
| **PO price anomalies** | Isolation Forest on log price vs material median, vs the vendor's previous price, and order-size ratio | Catches the injected ×10 unit slips and off-contract prices |

Metrics are written to `models/metrics.json` on every training run.

---

## Deploy so it stays live

**Streamlit Community Cloud (free):** push this folder to a GitHub repo, go to
share.streamlit.io → *New app*, and pick `app.py`. Generated CSVs and models are git-ignored, so the
app rebuilds them on its first start (deterministic, seed 42).

**Docker / any VM:** `docker build -t sap-mm-dashboard . && docker run -p 8501:8501 sap-mm-dashboard`.

---

## SAC → Streamlit mapping

| SAC concept | Here |
|---|---|
| Analytic model (dimensions, measures) | `src/data/loader.py` → `MMModel` fact tables |
| Calculated measures | `src/analytics/*.py` (unit-tested) |
| Story pages | `views/*.py` |
| Story filters / input controls | Sidebar filters (`src/ui/state.py`) |
| Numeric point / KPI tile | `kpi_row()` with sparkline and target meter |
| Smart Predict | `src/ml/` (forecast, classification, anomaly detection) |

*All company, vendor and material names are fictional.*
