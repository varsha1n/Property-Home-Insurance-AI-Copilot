import os
import json


MEMORY_DIR = "memory/sessions"


# ============================================================
# CREATE MEMORY DIRECTORY
# ============================================================

os.makedirs(MEMORY_DIR, exist_ok=True)


# ============================================================
# GET MEMORY FILE PATH
# ============================================================

def get_memory_path(user_id):

    return f"{MEMORY_DIR}/{user_id}.json"


# ============================================================
# LOAD USER MEMORY
# ============================================================

def load_memory(user_id):

    memory_path = get_memory_path(user_id)

    # If memory doesn't exist → create default
    if not os.path.exists(memory_path):

        default_memory = {
            "user_id": user_id,
            "claim_history": [],
            "recent_queries": [],
            "tool_usage": [],
        }

        save_memory(user_id, default_memory)

        return default_memory

    with open(memory_path, "r") as f:

        memory = json.load(f)

    return memory


# ============================================================
# SAVE USER MEMORY
# ============================================================

def save_memory(user_id, memory_data):

    memory_path = get_memory_path(user_id)

    with open(memory_path, "w") as f:

        json.dump(memory_data, f, indent=4)


# ============================================================
# UPDATE MEMORY
# ============================================================

def update_memory(
    user_id,
    query,
    retrieved_topic=None,
    tool_used=None,
    claim_data=None
):

    memory = load_memory(user_id)

    # Recent Queries
    if query:
        memory["recent_queries"].append(query)

    # Retrieved Topics
    if retrieved_topic:
        memory["retrieved_topics"].append(retrieved_topic)

    # Tool Usage
    if tool_used:
        memory["tool_usage"].append(tool_used)

    # Claim History
    if claim_data:
        memory["claim_history"].append(claim_data)

    save_memory(user_id, memory)

    return memory