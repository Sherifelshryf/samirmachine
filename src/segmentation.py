"""
Turning arbitrary K-Means cluster numbers into meaningful customer segments.

K-Means numbers clusters 0..k-1 in an arbitrary order: cluster 0 is not
"better" than cluster 3, and the numbering can change between runs. So we
NEVER name a segment from its number. Instead:

1. For each cluster we take the *median* customer's Recency, Frequency and
   Monetary value (medians are robust to the extreme spenders in this data).
2. We express each median as a *population position* between 0 and 1:
   "what share of all customers does this cluster's typical customer beat?"
   For Recency, fewer days is better, so the position is reversed.
       r_pos = recency position   (1 = among the most recent buyers)
       f_pos = frequency position (1 = among the most frequent buyers)
       m_pos = monetary position  (1 = among the biggest spenders)
       value = average of f_pos and m_pos
3. Transparent rules (checked in order) assign a label:

   | Rule | Condition                                  | Segment              |
   |------|--------------------------------------------|----------------------|
   | 1    | value >= 0.80 and r_pos >= 0.70            | Champions            |
   | 2    | value >= 0.55 and r_pos >= 0.40            | Loyal Customers      |
   | 3    | value >= 0.55 and r_pos <  0.40            | At-Risk Customers    |
   | 4    | r_pos >= 0.50 and f_pos <  0.35            | New Customers        |
   | 5    | r_pos >= 0.40 and f_pos >= 0.35            | Potential Loyalists  |
   | 6    | value <  0.35 and r_pos <  0.35            | Hibernating Customers|
   | 7    | otherwise                                  | Needs Attention      |

   f_pos < 0.35 means the cluster's typical customer has ordered only once
   (about a third of all customers are one-time buyers).
   Labels appear only if a cluster actually behaves that way, so a label the
   data does not support is simply not used.
4. If two clusters receive the same label, they are ranked by value and
   given a qualifier such as "(Higher Value)" / "(Lower Value)".
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import RFM_FEATURES

# Thresholds used by the labelling rules (documented in the table above).
CHAMPION_VALUE, CHAMPION_RECENCY = 0.80, 0.70
LOYAL_VALUE, ACTIVE_RECENCY = 0.55, 0.40
NEW_RECENCY, NEW_FREQUENCY = 0.50, 0.35
HIBERNATING_VALUE, HIBERNATING_RECENCY = 0.35, 0.35

SEGMENT_ORDER = [
    "Champions",
    "Loyal Customers",
    "Potential Loyalists",
    "New Customers",
    "Needs Attention",
    "At-Risk Customers",
    "Hibernating Customers",
]

SEGMENT_PLAYBOOK = {
    "Champions": {
        "description": "Bought very recently, buy often and spend the most. Your best customers.",
        "interpretation": "A small group that typically generates a large share of revenue. "
                          "Losing even a few of them has a visible financial impact.",
        "actions": [
            "Reward them: VIP programme, early access to new collections, loyalty perks.",
            "Ask for reviews and referrals - they are your strongest advocates.",
            "Avoid heavy discounting; they already buy at full price.",
        ],
    },
    "Loyal Customers": {
        "description": "Purchase regularly with above-average spend and are still active.",
        "interpretation": "The dependable revenue base. Many can be grown into Champions.",
        "actions": [
            "Up-sell and cross-sell higher-value or complementary products.",
            "Offer membership tiers or volume-based incentives.",
            "Personalised recommendations based on past baskets.",
        ],
    },
    "Potential Loyalists": {
        "description": "Recent customers with moderate frequency and spend.",
        "interpretation": "Engaged but not yet committed; the right nudge can make them loyal.",
        "actions": [
            "Onboarding sequences and second/third-purchase incentives.",
            "Recommend best-sellers related to their first purchases.",
            "Invite them to the loyalty programme.",
        ],
    },
    "New Customers": {
        "description": "Bought recently but only once or very few times, with low spend so far.",
        "interpretation": "First impressions matter: most one-time buyers never return "
                          "without follow-up.",
        "actions": [
            "Welcome email series with brand story and support information.",
            "Time-limited offer on the second order.",
            "Collect feedback on the first purchase experience.",
        ],
    },
    "Needs Attention": {
        "description": "Average-to-low value customers whose activity is starting to fade.",
        "interpretation": "Not lost yet, but drifting. Cheap re-engagement now is easier than "
                          "win-back later.",
        "actions": [
            "Re-engagement campaigns with limited-time offers.",
            "Highlight new arrivals and seasonal products.",
            "Survey them to learn why they buy less.",
        ],
    },
    "At-Risk Customers": {
        "description": "Used to buy often and spend well, but have not purchased for a long time.",
        "interpretation": "High historical value that is slipping away - the most important "
                          "group for retention spending.",
        "actions": [
            "Personalised win-back campaign referencing past favourite products.",
            "Stronger incentive (discount / free shipping) with a deadline.",
            "Direct outreach from account managers for the biggest past spenders.",
        ],
    },
    "Hibernating Customers": {
        "description": "Last purchase long ago, few orders and low spend.",
        "interpretation": "Low value and inactive. Large marketing spend here rarely pays back.",
        "actions": [
            "Low-cost automated reactivation emails only.",
            "Include in broad seasonal campaigns; do not prioritise.",
            "Clean them from expensive channels (e.g. printed mail).",
        ],
    },
}


def population_position(values: pd.Series, point: float) -> float:
    """
    Share of `values` below `point`, counting ties as half (mid-rank percentile).

    Returns a number in [0, 1].
    """
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        raise ValueError("Cannot compute a position in an empty population.")
    below = (values < point).mean()
    equal = (values == point).mean()
    return float(below + 0.5 * equal)


def label_from_positions(r_pos: float, f_pos: float, m_pos: float) -> str:
    """Apply the documented rules to one cluster's population positions."""
    value = (f_pos + m_pos) / 2
    if value >= CHAMPION_VALUE and r_pos >= CHAMPION_RECENCY:
        return "Champions"
    if value >= LOYAL_VALUE and r_pos >= ACTIVE_RECENCY:
        return "Loyal Customers"
    if value >= LOYAL_VALUE:
        return "At-Risk Customers"
    if r_pos >= NEW_RECENCY and f_pos < NEW_FREQUENCY:
        return "New Customers"
    if r_pos >= ACTIVE_RECENCY and f_pos >= NEW_FREQUENCY:
        return "Potential Loyalists"
    if value < HIBERNATING_VALUE and r_pos < HIBERNATING_RECENCY:
        return "Hibernating Customers"
    return "Needs Attention"


def _qualifiers(n: int) -> list[str]:
    if n == 2:
        return ["Higher Value", "Lower Value"]
    if n == 3:
        return ["Higher Value", "Mid Value", "Lower Value"]
    return [f"Tier {i}" for i in range(1, n + 1)]


def label_clusters(rfm: pd.DataFrame, clusters: np.ndarray | pd.Series) -> pd.DataFrame:
    """
    Derive a segment label for every cluster from its actual RFM behaviour.

    Returns one row per cluster with medians, means, population positions,
    the base label (e.g. "Loyal Customers") and the final unique Segment name.
    """
    data = rfm[RFM_FEATURES].copy()
    data["Cluster"] = np.asarray(clusters)
    medians = data.groupby("Cluster")[RFM_FEATURES].median()
    means = data.groupby("Cluster")[RFM_FEATURES].mean()

    rows = []
    for cluster, med in medians.iterrows():
        # Recency: lower is better -> reverse the position.
        r_pos = 1 - population_position(rfm["Recency"], med["Recency"])
        f_pos = population_position(rfm["Frequency"], med["Frequency"])
        m_pos = population_position(rfm["Monetary"], med["Monetary"])
        rows.append(
            {
                "Cluster": int(cluster),
                "Median Recency": med["Recency"],
                "Median Frequency": med["Frequency"],
                "Median Monetary": med["Monetary"],
                "Mean Recency": means.loc[cluster, "Recency"],
                "Mean Frequency": means.loc[cluster, "Frequency"],
                "Mean Monetary": means.loc[cluster, "Monetary"],
                "r_pos": round(r_pos, 3),
                "f_pos": round(f_pos, 3),
                "m_pos": round(m_pos, 3),
                "value_pos": round((f_pos + m_pos) / 2, 3),
                "BaseSegment": label_from_positions(r_pos, f_pos, m_pos),
            }
        )
    table = pd.DataFrame(rows)

    # Make segment names unique when several clusters share a base label.
    table["Segment"] = table["BaseSegment"]
    for base, grp in table.groupby("BaseSegment"):
        if len(grp) > 1:
            ordered = grp.sort_values(["value_pos", "r_pos"], ascending=False).index
            for idx, qualifier in zip(ordered, _qualifiers(len(grp))):
                table.loc[idx, "Segment"] = f"{base} ({qualifier})"

    order = {name: i for i, name in enumerate(SEGMENT_ORDER)}
    table["_order"] = table["BaseSegment"].map(order)
    table = table.sort_values(["_order", "value_pos"], ascending=[True, False])
    return table.drop(columns="_order").reset_index(drop=True)


def assign_segments(rfm: pd.DataFrame, clusters: np.ndarray, cluster_labels: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the RFM table with Cluster, Segment and BaseSegment columns."""
    out = rfm.copy()
    out["Cluster"] = np.asarray(clusters).astype(int)
    mapping = cluster_labels.set_index("Cluster")
    out["Segment"] = out["Cluster"].map(mapping["Segment"])
    out["BaseSegment"] = out["Cluster"].map(mapping["BaseSegment"])
    return out


def segment_summary(segmented: pd.DataFrame) -> pd.DataFrame:
    """
    Summary table: one row per segment with size, average RFM values and
    revenue contribution. Ordered from most to least valuable segment type.
    """
    total_customers = len(segmented)
    total_revenue = segmented["Monetary"].sum()
    summary = (
        segmented.groupby(["Segment", "BaseSegment", "Cluster"])
        .agg(
            Customers=("Monetary", "size"),
            AvgRecency=("Recency", "mean"),
            AvgFrequency=("Frequency", "mean"),
            AvgMonetary=("Monetary", "mean"),
            MedianRecency=("Recency", "median"),
            MedianFrequency=("Frequency", "median"),
            MedianMonetary=("Monetary", "median"),
            Revenue=("Monetary", "sum"),
        )
        .reset_index()
    )
    summary["CustomerShare"] = 100 * summary["Customers"] / total_customers
    summary["RevenueShare"] = 100 * summary["Revenue"] / total_revenue if total_revenue else 0.0
    order = {name: i for i, name in enumerate(SEGMENT_ORDER)}
    summary["_order"] = summary["BaseSegment"].map(order)
    summary = summary.sort_values(["_order", "AvgMonetary"], ascending=[True, False])
    return summary.drop(columns="_order").reset_index(drop=True)


def playbook_for(segment_name: str) -> dict:
    """Description, interpretation and marketing actions for a (possibly qualified) segment."""
    base = segment_name.split(" (")[0]
    return SEGMENT_PLAYBOOK.get(base, SEGMENT_PLAYBOOK["Needs Attention"])
