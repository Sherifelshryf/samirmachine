"""
RFM Customer Segment Studio - Customer Intelligence & Behavioral Analytics Platform.

Entry point of the Streamlit application. Run with:

    streamlit run app.py

This file only configures the page, applies the theme and defines the
navigation. Each page lives in its own file under pages/ (plus the home page
in ui/home.py). Data processing and machine learning live in src/.
"""

import streamlit as st

st.set_page_config(
    page_title="RFM Customer Segment Studio",
    page_icon=":material/insights:",
    layout="wide",
    initial_sidebar_state="expanded",
)

from ui.home import home  # noqa: E402  (must come after set_page_config)
from ui.state import render_sidebar_status  # noqa: E402
from ui.theme import apply_theme  # noqa: E402

apply_theme()

st.logo("assets/logo.svg", size="large")

PAGES = {
    "Overview": [
        st.Page(home, title="Home", icon=":material/home:", default=True, url_path="home"),
        st.Page("pages/0_Data_Overview.py", title="Data Overview & Cleaning",
                icon=":material/table_chart:", url_path="data"),
    ],
    "Analytics": [
        st.Page("pages/1_Executive_Dashboard.py", title="Executive Dashboard",
                icon=":material/dashboard:", url_path="executive"),
        st.Page("pages/2_RFM_Analysis.py", title="RFM Analysis",
                icon=":material/analytics:", url_path="rfm"),
        st.Page("pages/3_ML_Clustering_Studio.py", title="ML Clustering Studio",
                icon=":material/hub:", url_path="clustering"),
        st.Page("pages/4_Customer_Segments.py", title="Customer Segments",
                icon=":material/groups:", url_path="segments"),
        st.Page("pages/5_Customer_Explorer.py", title="Customer Explorer",
                icon=":material/person_search:", url_path="explorer"),
        st.Page("pages/6_Reports_Insights.py", title="Reports & Insights",
                icon=":material/summarize:", url_path="reports"),
    ],
}

page = st.navigation(PAGES)
page.run()

# Rendered after the page so a page that stops early (e.g. missing dataset)
# shows only its own instructions.
render_sidebar_status()
