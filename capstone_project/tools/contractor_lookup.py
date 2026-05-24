# ============================================================
# tools/contractor_lookup.py
# ============================================================

import pandas as pd

# Load CSV once
contractor_df = pd.read_csv(
    "data/csv/ApprovedContractor_Network.csv"
)

def lookup_contractor(
    trade_type,
    city_region=None,
    emergency=False
):

    filtered = contractor_df[
        contractor_df["trade_type"]
        .astype(str)
        .str.lower()
        .str.contains(trade_type.lower(), na=False)
    ]

    # Optional city filter
    if city_region:

        filtered = filtered[
            filtered["city_region"]
            .astype(str)
            .str.lower()
            .str.contains(city_region.lower(), na=False)
        ]

    # Emergency callout filter
    if emergency:

        filtered = filtered[
            filtered["emergency_callout"] == True
        ]

    # Active network only
    filtered = filtered[
        filtered["active_on_network"] == True
    ]

    # Sort by rating
    filtered = filtered.sort_values(
        by="rating_out_of_5",
        ascending=False
    )

    if filtered.empty:

        return {
            "error": "No contractor found."
        }

    contractor = filtered.iloc[0]

    return {

        "contractor_id":
            contractor["contractor_id"],

        "company_name":
            contractor["company_name"],

        "trade_type":
            contractor["trade_type"],

        "coverage_postcodes":
            contractor["coverage_postcodes"],

        "city_region":
            contractor["city_region"],

        "rating_out_of_5":
            contractor["rating_out_of_5"],

        "tier_approved":
            contractor["tier_approved"],

        "avg_response_days":
            contractor["avg_response_days"],

        "emergency_callout":
            contractor["emergency_callout"],

        "phone":
            contractor["phone"],

        "email":
            contractor["email"],

        "certifications":
            contractor["certifications"],

        "notes":
            contractor["notes"]
    }