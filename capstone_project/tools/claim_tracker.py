# ============================================================
# tools/claim_tracker.py
# ============================================================

CLAIMS_DB = {

    "CLM1001": {
        "status": "Under Review",
        "amount_gbp": 12500
    },

    "CLM1002": {
        "status": "Approved",
        "amount_gbp": 8900
    },

    "CLM1003": {
        "status": "Rejected",
        "amount_gbp": 0
    }
}

def track_claim(claim_id):

    claim = CLAIMS_DB.get(claim_id)

    if not claim:

        return {
            "error": "Claim ID not found."
        }

    return {

        "claim_id":
            claim_id,

        "status":
            claim["status"],

        "amount_gbp":
            claim["amount_gbp"]
    }