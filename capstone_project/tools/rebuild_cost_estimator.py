# ============================================================
# tools/rebuild_cost_estimator.py
# ============================================================

import pandas as pd

# Load CSV once
rebuild_df = pd.read_csv(
    "data/csv/RebuildingCost_Index_ByPropertyType.csv"
)

def estimate_rebuild_cost(
    property_type,
    region
):

    filtered = rebuild_df[

        rebuild_df["property_type"]
        .astype(str)
        .str.lower()
        .str.contains(property_type.lower(), na=False)

        &

        rebuild_df["region"]
        .astype(str)
        .str.lower()
        .str.contains(region.lower(), na=False)
    ]

    if filtered.empty:

        return {
            "error": "No rebuild estimate found."
        }

    row = filtered.iloc[0]

    return {

        "property_type":
            row["property_type"],

        "region":
            row["region"],

        "rebuild_cost_avg_per_sqm_gbp":
            row["rebuild_cost_avg_per_sqm_gbp"],

        "estimated_total_rebuild_low_gbp":
            row["estimated_total_rebuild_low_gbp"],

        "estimated_total_rebuild_high_gbp":
            row["estimated_total_rebuild_high_gbp"],

        "includes_professional_fees_pct":
            row["includes_professional_fees_pct"],

        "includes_vat_pct":
            row["includes_vat_pct"],

        "last_updated":
            row["last_updated"],

        "notes":
            row["notes"]
    }