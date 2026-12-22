"""Customer Explorer: search, filter, sort, inspect individual customers and export to CSV."""

import pandas as pd
import streamlit as st

from src.pipeline import customer_export_table
from src.segmentation import playbook_for
from src.visualization import ACCENT, customer_radar, line_over_time, ordered_segments
from ui.state import active_result, require_data
from ui.theme import callout, fmt_int, fmt_money, kpi_row, page_header, plot, section, segment_badge

page_header(
    "Customer 360",
    "Customer Explorer",
    "Search and filter customers, inspect an individual's RFM profile and segment, and export any "
    "selection to CSV.",
)

data = require_data()
result = active_result()
customers = result.segmented

SORT_OPTIONS = {
    "Monetary (total spend)": "Monetary",
    "Frequency (orders)": "Frequency",
    "Recency (days since last order)": "Recency",
    "RFM score": "RFM_Score",
    "Average order value": "AvgOrderValue",
    "CustomerID": "CustomerID",
}

# --------------------------------------------------------------------------- #
# Filters
# --------------------------------------------------------------------------- #
with st.container(border=True):
    c1, c2, c3 = st.columns([1.2, 2, 1.6])
    query = c1.text_input("Search CustomerID", placeholder="e.g. 12347",
                          help="Digits only. Partial IDs match every customer whose ID contains them.")
    segments = c2.multiselect("Segment", ordered_segments(customers["Segment"]),
                              placeholder="All segments")
    countries = c3.multiselect("Country", sorted(customers["Country"].unique()), placeholder="All countries")

    c1, c2, c3, c4, c5 = st.columns([1, 1, 1.2, 1.6, 1])
    max_spend_data = float(customers["Monetary"].max())
    min_spend = c1.number_input("Min spend (£)", min_value=0.0, max_value=max_spend_data, value=0.0, step=100.0)
    max_spend = c2.number_input("Max spend (£)", min_value=0.0, max_value=max_spend_data,
                                value=max_spend_data, step=100.0)
    max_recency = c3.slider("Max recency (days)", 1, int(customers["Recency"].max()),
                            int(customers["Recency"].max()))
    sort_label = c4.selectbox("Sort by", list(SORT_OPTIONS))
    descending = c5.radio("Order", ["Desc", "Asc"], horizontal=True) == "Desc"

# Validate inputs ------------------------------------------------------------
query = query.strip()
if query and not query.isdigit():
    st.warning("CustomerID must contain digits only - the search filter was ignored.")
    query = ""
if min_spend > max_spend:
    st.warning("Minimum spend is greater than maximum spend - the two values were swapped.")
    min_spend, max_spend = max_spend, min_spend

# Apply filters --------------------------------------------------------------
view = customers.reset_index()
mask = view["Monetary"].between(min_spend, max_spend) & (view["Recency"] <= max_recency)
if query:
    mask &= view["CustomerID"].astype(str).str.contains(query, regex=False)
if segments:
    mask &= view["Segment"].isin(segments)
if countries:
    mask &= view["Country"].isin(countries)
view = view[mask].sort_values(SORT_OPTIONS[sort_label], ascending=not descending)

kpi_row([
    {"label": "Matching customers", "value": fmt_int(len(view)), "sub": f"of {len(customers):,}"},
    {"label": "Revenue in selection", "value": fmt_money(view["Monetary"].sum()),
     "sub": f"{view['Monetary'].sum() / customers['Monetary'].sum():.1%} of total" if len(view) else "—"},
    {"label": "Median recency", "value": f"{view['Recency'].median():.0f} days" if len(view) else "—"},
    {"label": "Median orders", "value": f"{view['Frequency'].median():.0f}" if len(view) else "—"},
])

if view.empty:
    st.info("No customers match these filters. Try widening the spend or recency range.")
    st.stop()

export = customer_export_table(customers.loc[view["CustomerID"]])
st.download_button(
    "Export filtered customers to CSV", export.to_csv(index=False).encode("utf-8"),
    file_name="filtered_customers.csv", mime="text/csv", icon=":material/download:",
)
st.dataframe(
    view[["CustomerID", "Segment", "Recency", "Frequency", "Monetary", "AvgOrderValue",
          "R_Score", "F_Score", "M_Score", "RFM_Code", "Country"]],
    hide_index=True, height=380,
    column_config={
        "CustomerID": st.column_config.NumberColumn(format="%d"),
        "Monetary": st.column_config.NumberColumn(format="£%.2f"),
        "AvgOrderValue": st.column_config.NumberColumn("Avg order", format="£%.2f"),
    },
)

# --------------------------------------------------------------------------- #
# Individual customer
# --------------------------------------------------------------------------- #
section("Inspect a customer", "Choose any customer from the filtered list.")
ids = view["CustomerID"].tolist()
cid = st.selectbox("CustomerID", ids, index=0, format_func=lambda x: f"{x}")
cust = customers.loc[cid]
seg_median = customers[customers["Segment"] == cust["Segment"]][["Recency", "Frequency", "Monetary"]].median()

st.markdown(f"**Customer {cid}** &nbsp; {segment_badge(cust['Segment'])} &nbsp; "
            f"<span class='badge'>Cluster {int(cust['Cluster'])}</span> &nbsp; "
            f"<span class='badge'>RFM {cust['RFM_Code']}</span> &nbsp; "
            f"<span class='badge'>{cust['Country']}</span>", unsafe_allow_html=True)
kpi_row([
    {"label": "Recency", "value": f"{cust['Recency']} days",
     "sub": f"segment median {seg_median['Recency']:.0f}"},
    {"label": "Frequency", "value": f"{cust['Frequency']} orders",
     "sub": f"segment median {seg_median['Frequency']:.0f}"},
    {"label": "Monetary", "value": fmt_money(cust["Monetary"], 2),
     "sub": f"segment median {fmt_money(seg_median['Monetary'])}"},
    {"label": "Avg order value", "value": fmt_money(cust["AvgOrderValue"], 2),
     "sub": f"{fmt_int(cust['TotalItems'])} items bought"},
    {"label": "Customer since", "value": f"{cust['FirstPurchase']:%d %b %Y}",
     "sub": f"last order {cust['LastPurchase']:%d %b %Y}"},
])

c1, c2 = st.columns([1, 1.3])
with c1:
    plot(customer_radar(cust, customers))
    scores = pd.DataFrame({"Score": [cust["R_Score"], cust["F_Score"], cust["M_Score"], cust["RFM_Score"]]},
                          index=["Recency score", "Frequency score", "Monetary score", "Total RFM score"])
    st.dataframe(scores)
with c2:
    history = data.clean[data.clean["CustomerID"] == cid]
    # Every month of the dataset, with 0 for months without purchases (avoids lines bridging gaps).
    all_months = pd.date_range(data.clean["InvoiceDate"].min().to_period("M").to_timestamp(),
                               data.clean["InvoiceDate"].max().to_period("M").to_timestamp(), freq="MS")
    monthly = (history.assign(Month=history["InvoiceDate"].dt.to_period("M").dt.to_timestamp())
               .groupby("Month")["TotalPrice"].sum()
               .reindex(all_months, fill_value=0.0).rename_axis("Month").reset_index())
    plot(line_over_time(monthly, "Month", "TotalPrice", "Monthly spend", "Spend", money=True, color=ACCENT))
    orders = (history.groupby("InvoiceNo")
              .agg(Date=("InvoiceDate", "min"), Lines=("StockCode", "size"),
                   Items=("Quantity", "sum"), Value=("TotalPrice", "sum"))
              .sort_values("Date", ascending=False).reset_index())
    st.dataframe(orders, hide_index=True, height=220,
                 column_config={"Value": st.column_config.NumberColumn(format="£%.2f"),
                                "Date": st.column_config.DatetimeColumn(format="DD MMM YYYY HH:mm")})

book = playbook_for(cust["Segment"])
callout(f"<b>Recommended action for this customer ({cust['Segment']}):</b> {book['actions'][0]}", "violet")
