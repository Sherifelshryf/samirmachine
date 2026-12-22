"""
Build notebooks/RFM_Analysis.ipynb from the cells defined below.

Usage:
    python scripts/build_notebook.py            # write the notebook (no outputs)
    jupyter nbconvert --to notebook --execute --inplace notebooks/RFM_Analysis.ipynb

Keeping the notebook source in a script makes it easy to review and regenerate.
"""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
cells = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip()))


# --------------------------------------------------------------------------- #
md("""
# RFM Customer Segment Studio
## Customer Intelligence & Behavioral Analytics with RFM and K-Means

**Course project - Machine Learning**

This notebook documents the complete machine learning workflow behind the
*RFM Customer Segment Studio* dashboard:

1. Project introduction
2. Dataset description
3. Data loading
4. Exploratory data analysis (EDA)
5. Data cleaning
6. RFM feature engineering
7. Feature transformation and scaling
8. Optimal cluster selection
9. K-Means training
10. Model evaluation
11. Cluster interpretation
12. Business recommendations
13. Conclusion

All code calls the same functions as the Streamlit app (package `src/`), so the
numbers here are exactly the numbers shown in the dashboard.
""")

md("""
## 1. Project introduction

**Problem.** An online retailer has hundreds of thousands of transactions but no
structured view of *who* its customers are. Treating every customer the same wastes
marketing budget: loyal high spenders receive the same discount emails as customers
who bought once a year ago.

**Goal.** Group customers by purchasing behaviour so the business can target each
group with an appropriate action (reward, up-sell, win back, ...).

**Approach.**
* Summarise each customer with three behavioural features - **R**ecency,
  **F**requency and **M**onetary value (RFM).
* Use **K-Means clustering** (unsupervised learning) to discover groups of customers
  with similar RFM profiles.
* Interpret each cluster from its real RFM values and turn it into a named segment
  with business recommendations.

**Why unsupervised?** There is no column saying which customers are "Champions" or
"At-Risk". We do not have ground-truth labels, so classification is impossible;
clustering finds structure in the data without labels.
""")

md("""
## 2. Dataset description

**Source:** UCI Machine Learning Repository - *Online Retail* dataset
(<https://archive.ics.uci.edu/dataset/352/online+retail>), licence CC BY 4.0.

A UK-based online retailer selling mainly unique all-occasion gifts; many customers are
wholesalers. Transactions from **01 Dec 2010 to 09 Dec 2011**.

| Column | Meaning |
|---|---|
| InvoiceNo | Invoice number. Starts with **C** for cancellations |
| StockCode | Product code |
| Description | Product name |
| Quantity | Units per line (negative for returns/cancellations) |
| InvoiceDate | Date and time of the invoice |
| UnitPrice | Price per unit in pounds sterling (£) |
| CustomerID | 5-digit customer identifier (may be missing) |
| Country | Customer's country |
""")

md("## 3. Data loading")

code("""
import sys
from pathlib import Path

# Make the project root importable (the notebook lives in notebooks/)
PROJECT_ROOT = Path.cwd().resolve()
if PROJECT_ROOT.name == "notebooks":
    PROJECT_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import DATASET_PATH, RANDOM_STATE, N_INIT, K_MIN, K_MAX, RFM_FEATURES
from src.data_loader import check_dataset, load_dataset
from src import eda
from src.preprocessing import clean_transactions
from src.rfm_analysis import reference_date, compute_rfm, score_rfm, rfm_descriptive_stats, score_value_ranges
from src.clustering import scaled_features, train_kmeans, pca_projection, save_model, load_model
from src.evaluation import (evaluate_k_range, recommend_k, cluster_quality, stability_check,
                            interpret_silhouette, METRIC_LIMITATIONS)
from src.segmentation import label_clusters, assign_segments, segment_summary, playbook_for
from src.visualization import set_static_style, segment_color_map, SERIES

set_static_style()
pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 160)
pd.set_option("display.float_format", lambda x: f"{x:,.2f}")
""")

code("""
status = check_dataset(DATASET_PATH)
print(status.message)
if not status.exists:
    # Stop here with clear instructions - no fake data is generated.
    raise FileNotFoundError(status.message)

raw = load_dataset(DATASET_PATH)
print(f"Shape: {raw.shape[0]:,} rows x {raw.shape[1]} columns")
raw.head()
""")

md("""
## 4. Exploratory data analysis

### 4.1 Structure, data types and missing values
""")

code("""
overview = eda.dataset_overview(raw)
pd.Series(overview).to_frame("value")
""")

code("eda.column_summary(raw)")

md("""
**Observations**
* About a quarter of rows have **no CustomerID**. They cannot be assigned to any customer.
* `InvoiceNo` and `StockCode` mix digits and letters, so they are read as text.
* There are thousands of exact **duplicate** rows and many **cancellation** lines.
""")

md("### 4.2 Transaction and revenue statistics")
code("eda.numeric_summary(raw)")

md("""
Quantity and UnitPrice contain **negative values** (cancellations and accounting
adjustments) and extreme values in both directions (e.g. an order of 80,995 units that
was cancelled the same day). The median line is small (a few units, a few pounds),
while the maximum is enormous - a strongly **right-skewed** distribution.
""")

md("### 4.3 Transactions and revenue over time")
code("""
monthly_raw = eda.monthly_trend(raw)
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
axes[0].plot(monthly_raw["Month"], monthly_raw["Invoices"], marker="o", color=SERIES[0])
axes[0].set(title="Invoices per month (raw)", xlabel="Month", ylabel="Invoices")
axes[1].plot(monthly_raw["Month"], monthly_raw["Revenue"], marker="o", color=SERIES[6])
axes[1].set(title="Revenue per month (raw)", xlabel="Month", ylabel="Revenue (£)")
for ax in axes:
    ax.tick_params(axis="x", rotation=45)
plt.tight_layout(); plt.show()

complete = monthly_raw.iloc[:-1]
peak = complete.loc[complete["Revenue"].idxmax()]
print(f"Peak complete month: {peak['Month']:%B %Y} (£{peak['Revenue']:,.0f})")
print(f"Data ends on {raw['InvoiceDate'].max():%d %B %Y} -> the last month is partial.")
""")

md("""
Sales rise strongly in the autumn and peak before Christmas - typical for a gift
retailer. The final month (December 2011) only covers 9 days, so its drop is an
artefact of the data extraction date, not a real decline.
""")

md("### 4.4 Countries and products")
code("""
countries = eda.country_summary(raw, top_n=10)
products = eda.top_products(raw, top_n=10, by="Quantity")

fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
sns.barplot(data=countries, y="Country", x="Revenue", color=SERIES[0], ax=axes[0])
axes[0].set(title="Top 10 countries by revenue", xlabel="Revenue (£)", ylabel="")
sns.barplot(data=products.assign(Label=products["Description"].str.slice(0, 30)),
            y="Label", x="Quantity", color=SERIES[2], ax=axes[1])
axes[1].set(title="Top 10 products by units sold", xlabel="Units", ylabel="")
plt.tight_layout(); plt.show()
countries[["Country", "Revenue", "Customers", "Revenue share %"]]
""")

md("### 4.5 Distribution of quantities and unit prices")
code("""
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
for ax, col, color in zip(axes, ["Quantity", "UnitPrice"], [SERIES[0], SERIES[6]]):
    lo, hi = raw[col].quantile([0.01, 0.99])
    sns.histplot(raw.loc[raw[col].between(lo, hi), col], bins=60, ax=ax, color=color)
    ax.set_yscale("log")
    ax.set(title=f"{col} (central 98% of values, log count)", xlabel=col)
plt.tight_layout(); plt.show()
""")

md("""
Both distributions are heavily right-skewed: most lines are small, a few are huge.
The same pattern will appear in customer-level spending, which is why the model
uses a **log transformation** later.
""")

md("""
## 5. Data cleaning

Every rule is applied in `src/preprocessing.py` and recorded in an audit trail.
The original Excel file is **never modified**; cleaning works on a copy.

| Step | Rule | Reason |
|---|---|---|
| 1 | Standardise types | Text IDs, datetime, numeric quantity/price |
| 2 | Drop exact duplicates | Would double-count orders |
| 3 | Drop missing CustomerID | RFM is per customer |
| 4 | Drop cancellations **and the purchases they exactly reverse** | Refunded orders are not real spending |
| 5 | Drop non-numeric invoices | e.g. 'A' bad-debt adjustments |
| 6 | Drop quantity <= 0 | Not a sale |
| 7 | Drop unit price <= 0 | Free items / adjustments |
| 8 | Drop non-product stock codes | POST, M, D, BANK CHARGES, ... are fees |
""")

code("""
clean, report = clean_transactions(raw)
print(f"Records before cleaning: {report.raw_rows:,}")
print(f"Records after cleaning:  {report.clean_rows:,}  ({report.total_removed / report.raw_rows:.1%} removed)")
print(f"Purchase lines removed because they were exactly cancelled: {report.matched_cancellation_pairs:,}")
report.to_frame().drop(columns="Reason")
""")

md("""
**Why match cancellations to purchases?** Simply deleting the 'C' lines would keep the
original purchase. Example: customer 12346 bought 74,215 units for £77,183 and cancelled
the whole order minutes later. Without matching, this customer would look like one of
the most valuable in the dataset. With matching, both lines are removed and the customer
has no valid purchases left. The check below confirms this.
""")

code("""
print("Customer 12346 in raw data:", (raw["CustomerID"] == 12346).sum(), "lines")
print("Customer 12346 in clean data:", (clean["CustomerID"] == 12346).sum(), "lines")
print("Original file unchanged:", len(raw) == overview["records"])
clean[["InvoiceNo", "StockCode", "Quantity", "UnitPrice", "TotalPrice", "CustomerID", "InvoiceDate"]].head()
""")

md("""
## 6. RFM feature engineering

* **Recency** = days between the customer's last purchase and the reference date.
* **Frequency** = number of distinct valid invoices.
* **Monetary** = total spend, the sum of `TotalPrice = Quantity x UnitPrice`.

**Reference date.** The last transaction is on 09 Dec 2011. Measuring from *today* would
make every customer look inactive for years. We use **last transaction date + 1 day**, as
if the analysis ran the day after the data was extracted. The most recent customers then
get Recency = 1 instead of 0.
""")

code("""
ref = reference_date(clean)
print("Last transaction:", clean["InvoiceDate"].max())
print("Reference date:  ", ref.date())

rfm = compute_rfm(clean, ref)
print(f"Customers: {len(rfm):,}")
rfm[RFM_FEATURES + ["AvgOrderValue", "Country"]].head()
""")

md("Independent check: computing RFM directly with pandas gives exactly the same result as the module.")
code("""
manual = clean.groupby("CustomerID").agg(
    last=("InvoiceDate", "max"),
    Frequency=("InvoiceNo", "nunique"),
    Monetary=("TotalPrice", "sum"),
)
manual["Recency"] = (ref - manual["last"].dt.normalize()).dt.days
assert (manual["Recency"] == rfm["Recency"]).all()
assert (manual["Frequency"] == rfm["Frequency"]).all()
assert np.allclose(manual["Monetary"], rfm["Monetary"])
print("RFM values verified.")
""")

code("rfm_descriptive_stats(rfm)")

code("""
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col, color in zip(axes, RFM_FEATURES, [SERIES[0], SERIES[2], SERIES[6]]):
    sns.histplot(rfm[col], bins=50, ax=ax, color=color)
    ax.set(title=f"{col} distribution", xlabel=col)
plt.tight_layout(); plt.show()
""")

md("Top customers by monetary value and by purchase frequency:")
code("""
display(rfm.nlargest(10, "Monetary")[RFM_FEATURES + ["Country"]])
display(rfm.nlargest(10, "Frequency")[RFM_FEATURES + ["Country"]])
""")

md("""
### 6.1 RFM scores (1-5)

Each feature is converted to a score from 1 (worst) to 5 (best) using percentile ranks
(roughly quintiles).

* **R score is reversed**: fewer days since the last purchase is better, so the lowest
  Recency values get score 5.
* Tied values share the same score. Because about a third of customers ordered exactly
  once, a Frequency score level can be empty. This is more honest than splitting
  identical customers arbitrarily.
""")

code("""
scored = score_rfm(rfm)
display(scored[["Recency", "Frequency", "Monetary", "R_Score", "F_Score", "M_Score", "RFM_Code", "RFM_Score"]].head())
score_value_ranges(scored)
""")

md("""
## 7. Feature transformation and scaling

K-Means groups points by **Euclidean distance**, so two problems must be fixed first:

1. **Skewness** - a few customers spend 100x the median. Their huge values would
   dominate distances. `log1p(x) = log(1 + x)` compresses the long tail (and handles 0).
2. **Different units** - Monetary is in thousands of pounds, Frequency in single digits.
   `StandardScaler` rescales each feature to mean 0 and standard deviation 1, so each
   feature contributes equally.

Both steps are part of the saved scikit-learn `Pipeline`, so new data is always
transformed in exactly the same way.
""")

code("""
log_rfm = np.log1p(rfm[RFM_FEATURES])
print(pd.DataFrame({"skew before": rfm[RFM_FEATURES].skew(), "skew after log1p": log_rfm.skew()}).round(2))

X = scaled_features(rfm)          # log1p -> StandardScaler
print("\\nScaled feature means:", X.mean(axis=0).round(3), " std:", X.std(axis=0).round(3))

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, i, col in zip(axes, range(3), RFM_FEATURES):
    sns.histplot(X[:, i], bins=40, ax=ax, color=SERIES[i * 3 % 8])
    ax.set(title=f"Scaled log1p({col})")
plt.tight_layout(); plt.show()
""")

md("""
## 8. Optimal cluster selection

We train K-Means for every k from 2 to 10 and compare:

* **Inertia / Elbow method** - within-cluster sum of squares; look for the bend.
* **Silhouette score** - separation vs cohesion (-1 to 1, higher is better).
* **Davies-Bouldin** (lower is better) and **Calinski-Harabasz** (higher is better).
""")

code("""
metrics = evaluate_k_range(X, K_MIN, K_MAX)
rec = recommend_k(metrics)
display(metrics.round(3))
rec
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
axes[0].plot(metrics["k"], metrics["inertia"], marker="o", color=SERIES[0])
axes[0].axvline(rec["elbow_k"], ls="--", color="grey")
axes[0].set(title=f"Elbow method (elbow at k={rec['elbow_k']})", xlabel="k", ylabel="Inertia")
axes[1].bar(metrics["k"], metrics["silhouette"], color=SERIES[6])
axes[1].set(title="Silhouette score by k", xlabel="k", ylabel="Mean silhouette")
plt.tight_layout(); plt.show()
""")

md("""
**Reading the results**

* The **silhouette** score is highest at **k = 2**. A 2-cluster solution just separates
  "active, valuable" from "inactive" customers - too coarse to drive different marketing
  actions. Silhouette is known to favour small k.
* The **elbow** (found automatically: the point furthest from the line joining the first
  and last inertia values) marks where extra clusters stop reducing inertia much.
* We therefore use the elbow value, verify that its silhouette is close to the other
  candidates with k >= 3, and check below that it is **stable** and **interpretable**.

No single metric proves which k is "correct". This is a reasoned choice using several
signals, and the dashboard lets the user explore any other k.
""")

md("## 9. K-Means training")
code("""
K = rec["recommended_k"]
model = train_kmeans(rfm, K, data_fingerprint="notebook")
labels = model.predict(rfm)
print(model.pipeline)
print(f"\\nk = {K}, random_state = {RANDOM_STATE}, n_init = {N_INIT}")
print("Cluster sizes:", np.bincount(labels))
""")

md("Saving and re-loading the model gives identical predictions (the app uses `models/saved_model.joblib`):")
code("""
import tempfile
tmp_path = Path(tempfile.gettempdir()) / "rfm_notebook_model.joblib"
save_model(model, tmp_path)
reloaded = load_model(tmp_path)
assert (reloaded.predict(rfm) == labels).all()
print("Saved and reloaded model predictions match.")
""")

md("## 10. Model evaluation")
code("""
quality = cluster_quality(model.transform(rfm), labels)
stab = stability_check(model.transform(rfm), K, labels)
print(f"Silhouette:          {quality['silhouette']:.3f} -> {interpret_silhouette(quality['silhouette'])}")
print(f"Davies-Bouldin:      {quality['davies_bouldin']:.3f}")
print(f"Calinski-Harabasz:   {quality['calinski_harabasz']:,.0f}")
print(f"Negative silhouette: {quality['negative_silhouette_pct']:.1f}% of customers")
print(f"Stability (ARI over {len(stab)} seeds): mean {stab['ARI'].mean():.3f}, min {stab['ARI'].min():.3f}")
quality["per_cluster"]
""")

code("""
coords, explained = pca_projection(model.transform(rfm))
cluster_labels = label_clusters(rfm, labels)
segmented = assign_segments(scored, labels, cluster_labels)
palette = segment_color_map(segmented["Segment"].unique().tolist())
order = segment_summary(segmented)["Segment"].tolist()

fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
sns.scatterplot(x=coords[:, 0], y=coords[:, 1], hue=segmented["Segment"], hue_order=order,
                palette=palette, s=12, alpha=0.7, linewidth=0, ax=axes[0])
axes[0].set(title=f"PCA projection ({explained.sum():.1%} of variance)", xlabel="PC1", ylabel="PC2")
axes[0].legend(fontsize=8)
sns.boxplot(x=quality["sample_silhouette"], y=segmented["Segment"], order=order, hue=segmented["Segment"],
            palette=palette, ax=axes[1], legend=False)
axes[1].axvline(0, ls=":", color="grey")
axes[1].set(title="Silhouette per customer by segment", xlabel="Silhouette", ylabel="")
plt.tight_layout(); plt.show()
""")

md("""
**Why not accuracy, precision, recall or F1?** These supervised metrics compare
predictions with known correct labels. In customer segmentation there are **no
ground-truth labels**: nobody has marked customers as "Champions" in advance. So we
evaluate with internal metrics, stability and business interpretability instead.

PCA is used **only for visualisation**: the model was trained on all three scaled RFM
features; PCA flattens them to 2-D so we can look at them.

**Limitations of the metrics:**
""")
code("""
for name, text in METRIC_LIMITATIONS.items():
    print(f"- {name}: {text}")
""")

md("""
**Limitations of K-Means**
* Sensitive to **outliers**: extreme customers pull centroids (reduced by log1p).
* Sensitive to **feature scaling**: hence StandardScaler.
* **k must be chosen** beforehand; different k give different segmentations.
* Assumes roughly **spherical** clusters of similar spread. Customer behaviour is a
  continuum, so the borders between segments are soft (see the negative silhouettes).
""")

md("""
## 11. Cluster interpretation

Cluster numbers from K-Means are **arbitrary**, so we never name a segment from its number.
For each cluster we take the median customer and compute where they rank in the whole
population (0 = lowest, 1 = highest; recency reversed). Documented rules turn these
positions into labels (see `src/segmentation.py`). A label is only used if a cluster
actually behaves that way.
""")

code("""
cluster_labels[["Cluster", "Median Recency", "Median Frequency", "Median Monetary",
                "r_pos", "f_pos", "m_pos", "value_pos", "Segment"]]
""")

code("""
summary = segment_summary(segmented)
summary[["Segment", "Customers", "CustomerShare", "AvgRecency", "AvgFrequency", "AvgMonetary",
         "Revenue", "RevenueShare"]].round(1)
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
sns.barplot(data=summary, y="Segment", x="CustomerShare", order=order, hue="Segment",
            palette=palette, legend=False, ax=axes[0])
axes[0].set(title="% of customers", xlabel="%", ylabel="")
sns.barplot(data=summary, y="Segment", x="RevenueShare", order=order, hue="Segment",
            palette=palette, legend=False, ax=axes[1])
axes[1].set(title="% of revenue", xlabel="%", ylabel="")
plt.tight_layout(); plt.show()
""")

md("## 12. Business recommendations")
code("""
for _, row in summary.iterrows():
    book = playbook_for(row["Segment"])
    print(f"\\n{row['Segment'].upper()}  ({row['Customers']:,} customers, "
          f"{row['RevenueShare']:.1f}% of revenue)")
    print("  Profile:", book["description"])
    print("  Why it matters:", book["interpretation"])
    for action in book["actions"]:
        print("   -", action)
""")

md("## 13. Conclusion")
code("""
top20 = eda.pareto_share(rfm["Monetary"], 0.2)
best = summary.sort_values("RevenueShare", ascending=False).iloc[0]
print(f"* {len(rfm):,} customers were segmented from {report.clean_rows:,} clean transactions.")
print(f"* The top 20% of customers generate {top20:.0%} of revenue.")
print(f"* {best['Segment']} are {best['CustomerShare']:.1f}% of customers but {best['RevenueShare']:.1f}% of revenue.")
print(f"* K-Means with k={K}: silhouette {quality['silhouette']:.3f}, stability ARI {stab['ARI'].mean():.3f}.")
""")

md("""
**Summary.** RFM turns raw transactions into three interpretable behavioural features.
After cleaning (including removing cancelled orders), a log transform and scaling,
K-Means finds customer groups whose median behaviour maps clearly to business segments.
The elbow method, silhouette analysis, Davies-Bouldin, Calinski-Harabasz and a
multi-seed stability check together support the chosen number of clusters, while
acknowledging that customer behaviour is continuous and segment borders are soft.

**Future work.** Add product-category or seasonality features, try clustering methods
that do not assume spherical clusters (Gaussian Mixture Models, DBSCAN), use more recent
data, and validate segments with A/B-tested marketing campaigns.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
out = ROOT / "notebooks" / "RFM_Analysis.ipynb"
out.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, out)
print(f"Wrote {out} ({len(cells)} cells)")
