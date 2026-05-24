# ============================================================
# tools/tool_dispatcher.py
# ============================================================
from langchain.tools import tool
from tools.damage_cost_estimator import (
    estimate_damage_cost
)

from tools.rebuild_cost_estimator import (
    estimate_rebuild_cost
)

from tools.contractor_lookup import (
    lookup_contractor
)

from tools.claim_tracker import (
    track_claim
)

def dispatch_tool(
    tool_name,
    tool_input
):

    # ========================================================
    # DAMAGE COST ESTIMATOR
    # ========================================================

    if tool_name == "damage_cost_estimator":

        return estimate_damage_cost(
            damage_type=tool_input.get("damage_type"),
            affected_component=tool_input.get(
                "affected_component"
            ),
            property_size_category=tool_input.get(
                "property_size_category"
            )
        )

    # ========================================================
    # REBUILD COST ESTIMATOR
    # ========================================================

    elif tool_name == "rebuild_cost_estimator":

        return estimate_rebuild_cost(
            property_type=tool_input.get(
                "property_type"
            ),
            region=tool_input.get("region")
        )

    # ========================================================
    # CONTRACTOR LOOKUP
    # ========================================================

    elif tool_name == "contractor_lookup":

        return lookup_contractor(
            trade_type=tool_input.get("trade_type"),
            city_region=tool_input.get("city_region"),
            emergency=tool_input.get("emergency", False)
        )

    # ========================================================
    # CLAIM TRACKER
    # ========================================================

    elif tool_name == "claim_tracker":

        return track_claim(
            claim_id=tool_input.get("claim_id")
        )

    # ========================================================
    # UNKNOWN TOOL
    # ========================================================

    else:

        return {
            "error": f"Unknown tool: {tool_name}"
        }