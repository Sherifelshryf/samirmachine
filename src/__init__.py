"""
RFM Customer Segment Studio - core package.

Modules
-------
config         paths and constants shared by every module
data_loader    find, validate and load the UCI Online Retail dataset
eda            exploratory data analysis summaries
preprocessing  documented cleaning pipeline with an audit trail
rfm_analysis   Recency / Frequency / Monetary features and 1-5 scores
clustering     log1p -> StandardScaler -> K-Means pipeline, saving/loading
evaluation     elbow, silhouette, Davies-Bouldin, Calinski-Harabasz, stability
segmentation   behaviour-based segment labels and summaries
insights       plain-language findings computed from the data
visualization  Plotly (dashboard) and Matplotlib/Seaborn (static) charts
pipeline       end-to-end orchestration used by the app, CLI and tests

This package contains no Streamlit code, so it can be reused from the
notebook, scripts and tests.
"""

__version__ = "1.0.0"
