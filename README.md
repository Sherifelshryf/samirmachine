# RFM Customer Segment Studio

A machine learning project that groups the customers of an online retailer using RFM analysis (Recency, Frequency, Monetary) and K-Means clustering, with an interactive Streamlit dashboard to explore the results. It uses the public UCI "Online Retail" dataset.

## Features

The dashboard has a home page and seven pages:

- **Data Overview & Cleaning**: dataset profile, exploratory charts, and the cleaning log (rows before and after every step, with the reason).
- **Executive Dashboard**: headline KPIs, revenue trend, segment distribution and plain-language insights.
- **RFM Analysis**: Recency, Frequency and Monetary distributions, 1-5 scores, correlations and the full customer RFM table.
- **ML Clustering Studio**: Elbow method, Silhouette, Davies-Bouldin, Calinski-Harabasz, stability across seeds (ARI), a preview of any valid k, PCA and 3-D views, cluster profiles, and a button to set a new active model for the whole app.
- **Customer Segments**: segment sizes, characteristics, revenue share and a marketing playbook per segment.
- **Customer Explorer**: search by CustomerID, filter by segment, spend, recency and country, sort, inspect one customer (RFM, cluster, order history) and export the filtered list to CSV.
- **Reports & Insights**: findings, recommendations, model performance and CSV downloads.

All figures in the app are computed from the dataset when the app runs. If the dataset file is missing, the app, the notebook and the command-line pipeline show where to download it. No sample data is generated in its place.

There is also a command-line pipeline (`run_pipeline.py`), a Jupyter notebook with the full workflow, and a pytest suite.

## Tech stack

| Area | Tools |
|---|---|
| Language | Python 3.10+ (the notebook was last run on Python 3.13) |
| Data | pandas, NumPy, OpenPyXL, PyArrow (parquet cache) |
| Machine learning | scikit-learn (KMeans, StandardScaler, PCA, metrics), Joblib |
| Charts | Plotly (dashboard), Matplotlib and Seaborn (notebook and PNG reports) |
| App | Streamlit 1.50+ (multi-page app with `st.navigation`) |
| Tests | pytest, Streamlit AppTest |

## Dataset

- **Source:** UCI Machine Learning Repository, *Online Retail*: <https://archive.ics.uci.edu/dataset/352/online+retail> (licence: CC BY 4.0; donated by Daqing Chen, 2015).
- **Content:** 541,909 transaction lines from a UK-based online gift retailer (many customers are wholesalers), 1 Dec 2010 to 9 Dec 2011. Columns: `InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country`.
- **Location:** `data/Online Retail.xlsx`. The file is included in this repo. The code never modifies it.

## Getting started

You need Python 3.10 or newer. Open a terminal in the project folder.

### Windows (Command Prompt or PowerShell)

```bat
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

In PowerShell you can also activate with `.\venv\Scripts\Activate.ps1`. If PowerShell refuses to run the activation script, run this once and try again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Dataset

Check that `data/Online Retail.xlsx` exists. If it does not, download it from the UCI link above, unzip it, and copy `Online Retail.xlsx` into the `data` folder.

## Running

Dashboard:

```bash
streamlit run app.py
```

It opens at <http://localhost:8501>. The first start reads the Excel file (about 20 seconds) and caches it in `data/.cache/`. Later starts are much faster.

Command-line pipeline (trains the model, then writes the model file, CSV reports and PNG charts):

```bash
python run_pipeline.py              # uses the recommended k
python run_pipeline.py --k 6        # use a chosen number of clusters
python run_pipeline.py --no-charts  # skip the PNG charts
```

`--k-min` and `--k-max` set the range of k values to evaluate (default 2 to 10).

Tests:

```bash
pytest
```

Notebook: open `notebooks/RFM_Analysis.ipynb` in VS Code or Jupyter (`pip install notebook`, then `jupyter notebook`) and choose **Run All**. `scripts/build_notebook.py` regenerates the notebook.

## How it works

```
Raw transactions -> Cleaning -> RFM per customer -> log1p -> StandardScaler -> K-Means -> Segment labels
   541,909 rows    388,345 rows   4,324 customers                            k from Elbow    from R, F, M
                                                                             + metrics       behaviour
```

### 1. Data cleaning (`src/preprocessing.py`)

| Step | Rule | Why |
|---|---|---|
| 1 | Standardise data types | IDs mix digits and letters, so they become text; dates become datetime |
| 2 | Remove exact duplicates | would double-count spending |
| 3 | Remove rows without CustomerID | RFM is per customer |
| 4 | Remove cancellations **and the purchases they exactly reverse** | refunded orders are not real spending |
| 5 | Remove non-numeric invoices | e.g. "A" bad-debt adjustments |
| 6 | Remove quantity <= 0 | not a sale |
| 7 | Remove unit price <= 0 | free items or adjustments |
| 8 | Remove non-product stock codes | POST, M, D, BANK CHARGES, AMAZONFEE and similar are fees |
| - | `TotalPrice = Quantity x UnitPrice` | money value of each line |

Step 4 matters. For example, customer 12346 ordered 74,215 units (£77,183) and cancelled the whole order minutes later. Dropping only the cancellation line would make this customer look like one of the best in the dataset.

### 2. RFM features (`src/rfm_analysis.py`)

- **Recency:** days since the customer's last purchase, measured from a reference date = last transaction date + 1 day (2011-12-10). Measuring from today would make everyone look inactive for years. The +1 day gives the most recent customers Recency = 1 instead of 0.
- **Frequency:** number of distinct valid invoices.
- **Monetary:** total spend (sum of TotalPrice).
- **Scores 1-5** from percentile ranks (roughly quintiles). Recency is reversed (fewer days = score 5). Tied customers always get the same score.

### 3. Transformation and scaling (`src/clustering.py`)

The RFM features are strongly right-skewed (Monetary skewness about 21.5). K-Means uses Euclidean distance, so:

1. `log1p(x) = log(1 + x)` compresses extreme values (Monetary skewness drops to about 0.35).
2. `StandardScaler` gives each feature mean 0 and standard deviation 1, so no feature dominates because of its units.

Both steps sit in the same scikit-learn `Pipeline` as K-Means and are saved together.

### 4. Choosing k and training (`src/evaluation.py`)

K-Means is trained for every k from 2 to 10 (`n_init=10`, `random_state=42`) and compared with the Elbow method (automatic "kneedle" detection), Silhouette, Davies-Bouldin and Calinski-Harabasz.

The rule: use the elbow, unless it is below 3 (k = 2 only splits "good" from "bad" customers, which is too coarse for marketing). In that case, use the best silhouette with k >= 3. In the ML Clustering Studio you can preview any valid k and make it the active model. The active model is saved to `models/saved_model.joblib` and used by every page.

The saved model stores a fingerprint of the dataset, the pipeline version and the scikit-learn version. If any of these change, the model is retrained instead of being reused.

### 5. Naming the segments (`src/segmentation.py`)

Cluster numbers are arbitrary, so segments are never named from them. For each cluster, the median customer's Recency, Frequency and Monetary are turned into population positions (0 = lowest, 1 = highest, Recency reversed). These rules then assign a label, checked in this order:

| Condition (value = mean of F and M positions) | Segment |
|---|---|
| value >= 0.80 and recency >= 0.70 | Champions |
| value >= 0.55 and recency >= 0.40 | Loyal Customers |
| value >= 0.55 and recency < 0.40 | At-Risk Customers |
| recency >= 0.50 and frequency < 0.35 (one-time buyers) | New Customers |
| recency >= 0.40 and frequency >= 0.35 | Potential Loyalists |
| value < 0.35 and recency < 0.35 | Hibernating Customers |
| otherwise | Needs Attention |

A label appears only if a cluster actually behaves that way. If two clusters get the same label, they are told apart as *Higher Value* / *Lower Value*.

## How the model is evaluated

Accuracy, precision, recall and F1 need known correct answers. Customer segments have no ground-truth labels, so these metrics do not apply. The project uses:

| Metric | Meaning | Limitation |
|---|---|---|
| Inertia / Elbow | within-cluster sum of squares | always falls as k grows; the elbow is partly subjective |
| Silhouette (-1 to 1, higher is better) | cohesion vs separation per customer | favours small k and round clusters |
| Davies-Bouldin (lower is better) | how similar each cluster is to its closest one | assumes convex clusters; sensitive to outliers |
| Calinski-Harabasz (higher is better) | between- vs within-cluster spread | biased towards K-Means-like solutions; no fixed scale |
| Stability (ARI) | agreement between runs with different random seeds | stable does not mean meaningful |
| Interpretability | do clusters differ clearly in R, F, M? | a judgement call |

PCA is used only to draw the clusters in 2-D. The model is trained on the three scaled RFM features. The app shows how much variance the two PCA components keep.

## Results

Results on the full dataset with the default settings. Reproduce them with `python run_pipeline.py`. The CSV files are in `outputs/reports/` and the charts in `outputs/charts/`.

**Cleaning:** 541,909 -> 388,345 transaction lines (28.3% removed, mostly 135,037 rows without CustomerID, 11,732 cancellation and reversed-purchase lines, and 5,268 duplicates). That leaves 4,324 customers.

**Choice of k:**

| k | Inertia | Silhouette | Davies-Bouldin | Calinski-Harabasz |
|---|---|---|---|---|
| 2 | 6,450 | **0.432** | **0.890** | **4,370** |
| 3 | 4,820 | 0.340 | 1.035 | 3,655 |
| 4 | 3,893 | 0.337 | 1.013 | 3,358 |
| **5** | **3,237** | 0.317 | 0.981 | 3,248 |
| 6 | 2,816 | 0.313 | 1.020 | 3,115 |
| 7-10 | 2,506 to 1,960 | 0.302 to 0.278 | about 0.99-1.02 | 3,006 to 2,694 |

The elbow is at **k = 5**. k = 2 scores best on the geometric metrics but only splits active, valuable customers from inactive ones. k = 5 has a silhouette of 0.317 (weak-to-moderate structure, which is common for real behaviour data where customers form a continuum), the best Davies-Bouldin among k >= 3, and is stable (mean ARI about 0.97 over 5 seeds).

**Segments (k = 5):**

| Segment | Customers | % customers | Avg recency (days) | Avg orders | Avg spend | % revenue |
|---|---|---|---|---|---|---|
| Champions | 379 | 8.8% | 14 | 19.4 | £12,013 | **54.8%** |
| Loyal Customers | 965 | 22.3% | 20 | 5.5 | £1,971 | 22.9% |
| New Customers | 869 | 20.1% | 30 | 1.6 | £366 | 3.8% |
| At-Risk Customers | 997 | 23.1% | 111 | 3.0 | £1,255 | 15.1% |
| Hibernating Customers | 1,114 | 25.8% | 218 | 1.2 | £259 | 3.5% |

**What it means for the business**

- Revenue is highly concentrated: 8.8% of customers (Champions) bring 54.8% of revenue, and the top 20% of customers bring about 74%. Keeping Champions is the top priority.
- At-Risk Customers used to buy regularly (3 orders, £1,255 on average) but have been away for about 4 months. They hold 15% of past revenue and are the best target for win-back campaigns.
- New Customers are recent one-time buyers. A second-purchase incentive is the main lever.
- Hibernating Customers are low-value and long inactive. Only low-cost automated reactivation is worth it.

## Limitations

- **K-Means assumptions:** roughly round clusters of similar spread. Customer behaviour is a continuum, so borders between segments are soft (some customers have a negative silhouette).
- **Outliers and scaling:** log1p and StandardScaler reduce their effect but do not remove it.
- **k has to be chosen:** different k values give different valid segmentations. The metrics support a choice but do not prove it.
- **Segment names** come from clear but hand-designed threshold rules.
- **Data:** one year (2010-2011) from one retailer; 25% of rows have no CustomerID; partial cancellations cannot always be matched to their original purchase; Monetary is gross merchandise value (postage and fees excluded).
- **No ground truth:** segments are checked with metrics and interpretability, not labels.

## Ideas for future work (not built yet)

- More features: product categories, average basket size, seasonality, tenure.
- Other algorithms: Gaussian Mixture Models, DBSCAN/HDBSCAN, hierarchical clustering.
- Customer Lifetime Value and churn-probability models.
- Time-based validation: do segments predict next-quarter behaviour?
- A/B-tested campaigns per segment.
- Scheduled retraining when new data arrives.

## Testing

`pytest` runs 54 tests:

- **Unit tests** on small hand-written fixtures with known answers: data validation, every cleaning rule (including cancellation matching), RFM values, score direction and ties, k validation, reproducibility, save/load, corrupted model files, elbow detection, metrics, labelling rules, and independence from cluster numbering.
- **Integration tests** on the real dataset: row counts, cleaning invariants, RFM totals, model reuse versus retraining, CSV exports.
- **UI tests** (Streamlit AppTest): every page renders without errors, navigation, customer search, invalid input (non-numeric ID, min spend above max spend), segment filter, k preview, model activation and saving, report downloads, and the missing-dataset screen.

Tests that need the dataset are skipped if it is not there.

## Project structure

```
├── app.py                      # Streamlit entry point: page config, theme, navigation
├── run_pipeline.py             # command-line pipeline: train, save model, export reports and charts
├── requirements.txt
├── pytest.ini
├── .streamlit/config.toml      # dark theme
├── assets/logo.svg
├── data/
│   └── Online Retail.xlsx      # the UCI dataset (never modified)
├── notebooks/
│   └── RFM_Analysis.ipynb      # full documented workflow, run on the real data
├── src/                        # data and ML logic (no Streamlit code)
│   ├── config.py               # paths and constants
│   ├── data_loader.py          # find, validate and load the data (with parquet cache)
│   ├── eda.py                  # exploratory summaries
│   ├── preprocessing.py        # cleaning pipeline and its log
│   ├── rfm_analysis.py         # RFM features and 1-5 scores
│   ├── clustering.py           # log1p -> scaler -> KMeans pipeline, save/load, PCA
│   ├── evaluation.py           # elbow, silhouette, Davies-Bouldin, Calinski-Harabasz, stability
│   ├── segmentation.py         # behaviour-based labels, summaries, playbooks
│   ├── insights.py             # plain-language findings computed from the data
│   ├── visualization.py        # Plotly and Matplotlib/Seaborn charts, shared colours
│   └── pipeline.py             # end-to-end steps used by the app, CLI and tests
├── ui/                         # Streamlit helpers
│   ├── theme.py                # CSS, KPI cards, headers, callouts
│   ├── state.py                # cached data and the single active model
│   └── home.py                 # home page
├── pages/                      # the seven dashboard pages
├── models/saved_model.joblib   # active model (pipeline + metadata)
├── outputs/
│   ├── charts/                 # PNG charts
│   └── reports/                # CSV reports
├── scripts/build_notebook.py   # regenerates the notebook
└── tests/                      # pytest suite (unit, integration, UI)
```

`src/` holds all data and ML logic. The dashboard, notebook, CLI and tests all call it. The dashboard loads and cleans the data once (cached), and every page uses the same cleaned data and the same active model.

## License

MIT, Sherif Mohamed Samir. See [LICENSE](LICENSE).
