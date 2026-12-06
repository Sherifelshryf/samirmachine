# RFM Customer Segment Studio
### Customer Intelligence & Behavioral Analytics Platform

An end-to-end machine learning project that segments the customers of a real online
retailer using **RFM analysis** (Recency, Frequency, Monetary) and **K-Means clustering**,
presented in a professional, interactive **Streamlit** dashboard.

---

## Table of contents
1. [Project overview](#1-project-overview)
2. [Problem statement](#2-problem-statement)
3. [Dataset](#3-dataset)
4. [Technologies](#4-technologies)
5. [Machine learning methodology](#5-machine-learning-methodology)
6. [Project architecture](#6-project-architecture)
7. [Installation](#7-installation)
8. [Running the project](#8-running-the-project)
9. [Model evaluation methodology](#9-model-evaluation-methodology)
10. [Results and interpretation](#10-results-and-interpretation)
11. [Limitations](#11-limitations)
12. [Future improvements](#12-future-improvements)
13. [Testing](#13-testing)
14. [Presenting the project: the ML workflow in plain words](#14-presenting-the-project-the-ml-workflow-in-plain-words)

---

## 1. Project overview

The application turns ~540,000 raw retail transactions into actionable customer segments:

* **Data Overview & Cleaning**: dataset profile, exploratory data analysis and a fully
  documented cleaning pipeline (records before/after every step).
* **Executive Dashboard**: headline KPIs, revenue trends, segment distribution and
  data-driven business insights.
* **RFM Analysis**: Recency/Frequency/Monetary distributions, 1–5 scoring, comparisons,
  correlations and the full customer RFM table.
* **ML Clustering Studio**: Elbow method, Silhouette, Davies–Bouldin, Calinski–Harabasz,
  stability (ARI), interactive choice of *k*, PCA and 3-D views, cluster profiles, and a
  button to activate a new model for the whole app.
* **Customer Segments**: segment sizes, characteristics, revenue contribution and marketing
  playbooks.
* **Customer Explorer**: search by CustomerID, filter by segment/spend/recency/country, sort,
  inspect any customer (RFM, cluster, order history) and export to CSV.
* **Reports & Insights**: business findings, recommendations, model performance and
  downloadable CSV reports.

Every number shown is computed from the real dataset at run time: nothing is hard-coded and
no sample data is ever substituted.

## 2. Problem statement

A retailer that treats every customer the same wastes marketing budget: loyal high spenders
receive the same discount emails as customers who bought once a year ago. The business needs
to know **which groups of customers exist, how valuable each group is, and what action suits
each group**.

There are no labels saying which customer is a "Champion" or "At-Risk", so this is an
**unsupervised learning** problem: we use clustering to discover groups of customers with
similar purchasing behaviour, then interpret those groups.

## 3. Dataset

* **Source:** UCI Machine Learning Repository, *Online Retail*:
  <https://archive.ics.uci.edu/dataset/352/online+retail> (licence: CC BY 4.0;
  donated by Daqing Chen, 2015).
* **Content:** 541,909 transaction lines of a UK-based online gift retailer
  (many customers are wholesalers), 01 Dec 2010 – 09 Dec 2011, 8 columns:
  `InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country`.
* **Expected location:** `data/Online Retail.xlsx`

If the file is missing, every page of the app (and the notebook and CLI) shows clear
instructions on where to download it and where to put it. **No fake data is generated.**

## 4. Technologies

| Area | Tools |
|---|---|
| Language | Python 3.10+ (tested on 3.13) |
| Data | pandas, NumPy, OpenPyXL, PyArrow (parquet cache) |
| Machine learning | scikit-learn (KMeans, StandardScaler, PCA, metrics), Joblib |
| Visualisation | Plotly (interactive), Matplotlib + Seaborn (notebook / PNG reports) |
| Application | Streamlit (multi-page app with `st.navigation`) |
| Quality | pytest, Streamlit AppTest |

## 5. Machine learning methodology

```
Raw transactions ─► Cleaning ─► RFM per customer ─► log1p ─► StandardScaler ─► K-Means ─► Segment labels
   541,909 rows    388,345 rows    4,324 customers                         k chosen by     derived from real
                                                                           Elbow + metrics  R, F, M behaviour
```

### 5.1 Data cleaning (`src/preprocessing.py`)
| Step | Rule | Why |
|---|---|---|
| 1 | Standardise data types | IDs mix digits and letters → text; dates → datetime |
| 2 | Remove exact duplicates | would double-count spending |
| 3 | Remove missing CustomerID | RFM is per customer |
| 4 | Remove cancellations **and the purchases they exactly reverse** | refunded orders are not real spending |
| 5 | Remove non-numeric invoices | e.g. "A" bad-debt adjustments |
| 6 | Remove quantity ≤ 0 | not a sale |
| 7 | Remove unit price ≤ 0 | free items / adjustments |
| 8 | Remove non-product codes | POST, M, D, BANK CHARGES, AMAZONFEE … are fees |
| – | `TotalPrice = Quantity × UnitPrice` | monetary value of each line |

Step 4 matters: e.g. customer 12346 ordered 74,215 units (£77,183) and cancelled the whole
order minutes later. Dropping only the cancellation line would make this customer look like
one of the best customers in the dataset. The original Excel file is never modified.

### 5.2 RFM features (`src/rfm_analysis.py`)
* **Recency**: days since the customer's last purchase, measured from a **reference date =
  last transaction date + 1 day** (2011-12-10). Measuring from today would make everyone look
  inactive for years; +1 day gives the most recent customers Recency = 1 rather than 0.
* **Frequency**: number of distinct valid invoices.
* **Monetary**: total spend (sum of TotalPrice).
* **Scores 1–5** from percentile ranks (≈ quintiles). Recency is **reversed** (fewer days →
  score 5). Tied customers always receive the same score.

### 5.3 Transformation and scaling (`src/clustering.py`)
RFM features are heavily right-skewed (Monetary skewness ≈ 21). K-Means uses Euclidean
distance, so:
1. `log1p(x) = log(1 + x)` compresses extreme values (skewness of Monetary drops from ≈ 21.5 to ≈ 0.35).
2. `StandardScaler` gives each feature mean 0 and standard deviation 1 so no feature
   dominates because of its units.

Both steps live in the same scikit-learn `Pipeline` as K-Means and are saved together.

### 5.4 Choosing k and training (`src/evaluation.py`)
K-Means is trained for every k from 2 to 10 (`n_init=10`, `random_state=42`) and compared
with the Elbow method (automatic "kneedle" detection), Silhouette, Davies–Bouldin and
Calinski–Harabasz. The recommendation rule is transparent: **use the elbow**, unless it is
below 3 (k=2 only separates "good" from "bad" customers, too coarse for marketing), in which
case use the best silhouette with k ≥ 3. The user can preview any valid k in the ML Studio
and activate it; the active model is saved to `models/saved_model.joblib` and used by every page.

### 5.5 Segment interpretation (`src/segmentation.py`)
Cluster numbers are arbitrary, so segments are **never named from cluster numbers**. For each
cluster, the median customer's Recency, Frequency and Monetary are converted to *population
positions* (0 = lowest, 1 = highest, Recency reversed), and documented rules assign labels:

| Condition (value = mean of F and M positions) | Segment |
|---|---|
| value ≥ 0.80 and recency ≥ 0.70 | Champions |
| value ≥ 0.55 and recency ≥ 0.40 | Loyal Customers |
| value ≥ 0.55 and recency < 0.40 | At-Risk Customers |
| recency ≥ 0.50 and frequency < 0.35 (one-time buyers) | New Customers |
| recency ≥ 0.40 and frequency ≥ 0.35 | Potential Loyalists |
| value < 0.35 and recency < 0.35 | Hibernating Customers |
| otherwise | Needs Attention |

A label appears only if a cluster actually behaves that way; if two clusters share a label
they are distinguished as *Higher/Lower Value*.

## 6. Project architecture

```
├── app.py                      # Streamlit entry point: page config, theme, navigation
├── run_pipeline.py             # Command-line pipeline: train, save model, export reports/charts
├── requirements.txt
├── pytest.ini
├── .streamlit/config.toml      # dark theme
├── assets/logo.svg
├── data/
│   └── Online Retail.xlsx      # the real UCI dataset (never modified)
├── notebooks/
│   └── RFM_Analysis.ipynb      # full documented workflow, executed on the real data
├── src/                        # data + ML logic (no Streamlit code)
│   ├── config.py               # paths and constants
│   ├── data_loader.py          # detect, validate, load (with parquet cache)
│   ├── eda.py                  # exploratory summaries
│   ├── preprocessing.py        # cleaning pipeline + audit trail
│   ├── rfm_analysis.py         # RFM features and 1-5 scores
│   ├── clustering.py           # log1p → scaler → KMeans pipeline, save/load, PCA
│   ├── evaluation.py           # elbow, silhouette, DB, CH, stability
│   ├── segmentation.py         # behaviour-based labels, summaries, playbooks
│   ├── insights.py             # plain-language findings computed from data
│   ├── visualization.py        # Plotly + Matplotlib/Seaborn charts, shared colours
│   └── pipeline.py             # end-to-end orchestration used by app, CLI and tests
├── ui/                         # Streamlit helpers
│   ├── theme.py                # CSS, KPI cards, headers, callouts
│   ├── state.py                # cached data + the single active model
│   └── home.py                 # home page
├── pages/
│   ├── 0_Data_Overview.py
│   ├── 1_Executive_Dashboard.py
│   ├── 2_RFM_Analysis.py
│   ├── 3_ML_Clustering_Studio.py
│   ├── 4_Customer_Segments.py
│   ├── 5_Customer_Explorer.py
│   └── 6_Reports_Insights.py
├── models/saved_model.joblib   # active model (pipeline + metadata)
├── outputs/
│   ├── charts/                 # PNG charts
│   └── reports/                # CSV reports
├── scripts/build_notebook.py   # regenerates the notebook
└── tests/                      # pytest suite (unit, integration, UI)
```

**Consistency by design.** `src/` contains all data and ML logic, and the dashboard, notebook,
CLI and tests all call it. The dashboard loads and cleans the data once (cached), and every
page reads the same cleaned data and the same single active model. The saved model stores a
fingerprint of the dataset, the pipeline version and the scikit-learn version; if any of these
change, the model is retrained automatically instead of producing inconsistent results.

## 7. Installation

You need **Python 3.10 or newer**. Open a terminal in the project folder.

### Windows (Command Prompt or PowerShell)
```bat
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
If PowerShell refuses to run the activation script, run this once and try again:
```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```
In PowerShell the activation command can also be written `.\venv\Scripts\Activate.ps1`.
When the environment is active the prompt starts with `(venv)`. Leave it with `deactivate`.

### macOS / Linux
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Dataset
Make sure `data/Online Retail.xlsx` exists. If not, download it from
<https://archive.ics.uci.edu/dataset/352/online+retail>, unzip, and copy
`Online Retail.xlsx` into the `data` folder.

## 8. Running the project

```bash
streamlit run app.py
```
The browser opens at <http://localhost:8501>. The first start reads the Excel file
(~20 seconds) and caches it in `data/.cache/`; later starts take about a second.

Other entry points:
```bash
python run_pipeline.py            # full pipeline in the terminal; writes model, CSV reports and PNG charts
python run_pipeline.py --k 6      # same with a chosen number of clusters
pytest                            # run all tests
```
Notebook: open `notebooks/RFM_Analysis.ipynb` in VS Code or Jupyter
(`pip install notebook` then `jupyter notebook`) and choose **Run All**.

## 9. Model evaluation methodology

**Why not accuracy, precision, recall or F1-score?** These supervised metrics compare
predictions with known correct answers. Customer segments have **no ground-truth labels**, so
these metrics cannot be computed and would be meaningless. The model is evaluated with:

| Metric | Meaning | Limitation |
|---|---|---|
| Inertia / Elbow | within-cluster sum of squares | always decreases with k; the elbow is partly subjective |
| Silhouette (−1…1, ↑) | cohesion vs separation per customer | favours small k and spherical clusters |
| Davies–Bouldin (↓) | similarity of each cluster to its closest one | assumes convex clusters; sensitive to outliers |
| Calinski–Harabasz (↑) | between- vs within-cluster dispersion | biased towards K-Means-like solutions; no fixed scale |
| Stability (ARI) | agreement between runs with different random seeds | stable ≠ meaningful |
| Interpretability | do clusters differ clearly in R, F, M? | judgement-based |

PCA is used **only to visualise** clusters in 2-D (it keeps ~94% of the variance); the model
is trained on the three scaled RFM features.

## 10. Results and interpretation

Results on the full dataset with the default settings (reproducible with `python run_pipeline.py`):

**Cleaning:** 541,909 → 388,345 transaction lines (28.3% removed: mostly 135,037 rows without
CustomerID, 11,732 cancellation and reversed-purchase lines, 5,268 duplicates); 4,324 customers.

**Choice of k:**

| k | Inertia | Silhouette | Davies–Bouldin | Calinski–Harabasz |
|---|---|---|---|---|
| 2 | 6,450 | **0.432** | **0.890** | **4,370** |
| 3 | 4,820 | 0.340 | 1.035 | 3,655 |
| 4 | 3,893 | 0.337 | 1.013 | 3,358 |
| **5** | **3,237** | 0.317 | 0.981 | 3,248 |
| 6 | 2,816 | 0.313 | 1.020 | 3,115 |
| 7–10 | 2,506 → 1,960 | 0.302 → 0.278 | ~0.99–1.02 | 3,006 → 2,694 |

The elbow is at **k = 5**. k = 2 scores best on the geometric metrics but only splits
active/valuable from inactive customers. k = 5 has a silhouette of 0.317 (weak-to-moderate
structure, typical for real behavioural data where customers form a continuum), the best
Davies–Bouldin among k ≥ 3, and is very stable (mean ARI ≈ 0.97 over 5 seeds).

**Segments (k = 5):**

| Segment | Customers | % customers | Avg recency (days) | Avg orders | Avg spend | % revenue |
|---|---|---|---|---|---|---|
| Champions | 379 | 8.8% | 14 | 19.4 | £12,013 | **54.8%** |
| Loyal Customers | 965 | 22.3% | 20 | 5.5 | £1,971 | 22.9% |
| New Customers | 869 | 20.1% | 30 | 1.6 | £366 | 3.8% |
| At-Risk Customers | 997 | 23.1% | 111 | 3.0 | £1,255 | 15.1% |
| Hibernating Customers | 1,114 | 25.8% | 218 | 1.2 | £259 | 3.5% |

**Business interpretation**
* Revenue is highly concentrated: **8.8% of customers (Champions) produce 54.8% of revenue**,
  and the top 20% of customers produce ~74%. Retaining Champions is the top priority.
* **At-Risk Customers** used to buy regularly (3 orders, £1,255 on average) but have been
  away for ~4 months; they hold 15% of historical revenue, the best target for win-back campaigns.
* **New Customers** are recent one-time buyers: a second-purchase incentive is the main lever.
* **Hibernating Customers** are low-value and long inactive; only low-cost automated
  reactivation is worthwhile.

## 11. Limitations

* **K-Means assumptions:** roughly spherical clusters of similar spread; customer behaviour is a
  continuum, so borders between segments are soft (some customers have negative silhouette).
* **Sensitivity to outliers and scaling:** reduced by log1p and StandardScaler, not eliminated.
* **k must be chosen**: different k give different (valid) segmentations; the metrics support
  but do not prove a choice.
* **Segment names** come from transparent but hand-designed threshold rules.
* **Data:** one year of 2010–2011 data from one retailer; 25% of rows have no CustomerID;
  partial cancellations cannot always be matched to their original purchase; Monetary uses
  gross merchandise value (postage and fees excluded).
* **No ground truth:** segments are validated by metrics and interpretability, not by labels.

## 12. Future improvements

* Additional features: product categories, average basket size, seasonality, tenure.
* Alternative algorithms: Gaussian Mixture Models (soft membership), DBSCAN/HDBSCAN
  (non-spherical clusters, outlier detection), hierarchical clustering.
* Customer Lifetime Value (CLV) prediction and churn-probability models.
* Time-based validation: do segments predict next-quarter behaviour?
* Business validation through A/B-tested campaigns per segment.
* Scheduled retraining when new transaction data arrives.

## 13. Testing

`pytest` runs **54 tests**:
* **Unit tests** on small hand-written fixtures with known answers: data validation, every
  cleaning rule (including cancellation matching), RFM values, scoring direction and ties,
  k validation, reproducibility, save/load, corrupted model files, elbow detection, metrics,
  labelling rules and independence from cluster numbering.
* **Integration tests** on the real dataset: row counts, cleaning invariants, RFM totals,
  model reuse versus retraining, CSV exports.
* **UI tests** (Streamlit AppTest): every page renders without errors, navigation, customer
  search, invalid input handling (non-numeric ID, min > max spend), segment filter, k preview,
  model activation and saving, report downloads, and the **missing-dataset** screen.

Tests that need the dataset are skipped automatically if it is absent.

## 14. Presenting the project: the ML workflow in plain words

1. **Data.** We start from 541,909 real purchase lines from an online gift shop.
2. **Cleaning.** We remove rows that do not represent a real customer purchase: missing
   customer, duplicates, cancelled orders (and the orders they cancel), zero prices and fees.
   We keep a log of every step and never change the original file.
3. **Features.** For every customer we compute three numbers: how many days since they last
   bought (**Recency**), how many orders they placed (**Frequency**) and how much they spent
   (**Monetary**).
4. **Preparation.** Spending is very uneven (a few customers spend 100× more), so we take the
   logarithm, then standardise the three features so each counts equally in distance calculations.
5. **Model.** K-Means places k centre points and repeatedly assigns each customer to the
   nearest centre and moves each centre to the average of its customers, until nothing changes.
6. **Choosing k.** We try k = 2…10. The elbow of the inertia curve suggests 5; silhouette and
   other metrics are compared, and the result is checked to be stable across random seeds.
   There are no true labels, so accuracy/F1 do not apply.
7. **Interpretation.** We name each cluster by comparing its typical customer with everyone
   else (e.g. recent + frequent + high spend = Champions), never by its cluster number.
8. **Action.** Each segment gets a marketing recommendation; the dashboard lets the business
   explore segments, individual customers and export lists for campaigns.
