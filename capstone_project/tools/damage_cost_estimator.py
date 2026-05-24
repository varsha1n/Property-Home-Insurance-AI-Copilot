# ============================================================
# tools/damage_cost_estimator.py
# ============================================================

import pandas as pd

# Load CSV once
damage_df = pd.read_csv(
    "data/csv/PropertyDamage_RepairCostTable.csv"
)

def estimate_damage_cost(
    damage_type,
    affected_component=None,
    property_size_category=None
):

    filtered = damage_df[
        damage_df["damage_type"]
        .astype(str)
        .str.lower()
        .str.contains(damage_type.lower(), na=False)
    ]

    if affected_component:

        filtered = filtered[
            filtered["affected_component"]
            .astype(str)
            .str.lower()
            .str.contains(affected_component.lower(), na=False)
        ]

    if property_size_category:

        filtered = filtered[
            filtered["property_size_category"]
            .astype(str)
            .str.lower()
            .str.contains(property_size_category.lower(), na=False)
        ]

    if filtered.empty:

        return {
            "error": "No matching repair estimate found."
        }

    row = filtered.iloc[0]

    return {

        "damage_type":
            row["damage_type"],

        "peril_category":
            row["peril_category"],

        "affected_component":
            row["affected_component"],

        "property_size_category":
            row["property_size_category"],

        "repair_cost_range_gbp":
            f"£{row['repair_cost_low_gbp']} - £{row['repair_cost_high_gbp']}",

        "average_repair_cost_gbp":
            row["repair_cost_avg_gbp"],

        "typical_labour_days":
            row["typical_labour_days"],

        "specialist_required":
            row["specialist_required"],

        "recommended_quotes":
            row["recommended_quotes"],

        "vat_included":
            row["vat_included"],

        "notes":
            row["notes"]
    }