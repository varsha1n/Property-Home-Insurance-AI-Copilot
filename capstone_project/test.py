# ============================================================
# main.py
# ============================================================

import os

from dotenv import load_dotenv
load_dotenv()

from huggingface_hub import InferenceClient

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_community.vectorstores import FAISS

from tools.tool_dispatcher import dispatch_tool


# ============================================================
# LOAD HUGGINGFACE CLIENT
# ============================================================

client = InferenceClient(

    model="meta-llama/Llama-3.1-8B-Instruct",

    token=os.getenv(
        "HUGGINGFACEHUB_API_TOKEN"
    )
)


# ============================================================
# LOAD VECTOR DATABASE
# ============================================================

VECTOR_DB_PATH = "insurance_vector_db"

embeddings = HuggingFaceEmbeddings(

    model_name="BAAI/bge-small-en-v1.5",

    model_kwargs={"device": "cpu"},

    encode_kwargs={"normalize_embeddings": True}
)

vectorstore = FAISS.load_local(

    VECTOR_DB_PATH,

    embeddings,

    allow_dangerous_deserialization=True
)


# ============================================================
# RETRIEVE CONTEXT
# ============================================================

def retrieve_context(query, k=5):

    results = vectorstore.similarity_search(
        query,
        k=k
    )

    contexts = []

    for i, doc in enumerate(results):

        contexts.append(

            f"""
RESULT {i+1}

SOURCE:
{doc.metadata}

CONTENT:
{doc.page_content}
"""
        )

    return "\n\n".join(contexts)


# ============================================================
# TOOL ROUTER
# ============================================================

def detect_tool(query):

    query = query.lower()

    # DAMAGE ESTIMATION
    if any(word in query for word in [

        "repair cost",
        "damage cost",
        "roof damage",
        "estimate damage",
        "storm damage",
        "roof tiles"

    ]):

        return "damage_cost_estimator"

    # CONTRACTOR LOOKUP
    elif any(word in query for word in [

        "contractor",
        "repair company",
        "roofing company"

    ]):

        return "contractor_lookup"

    # REBUILD ESTIMATION
    elif any(word in query for word in [

        "rebuild",
        "reconstruction",
        "rebuilding cost"

    ]):

        return "rebuild_cost_estimator"

    # CLAIM TRACKING
    elif any(word in query for word in [

        "claim status",
        "track claim",
        "claim update"

    ]):

        return "claim_tracker"

    return None


# ============================================================
# BUILD TOOL INPUTS
# ============================================================

def build_tool_input(tool_name, query):

    query = query.lower()

    # DAMAGE TOOL
    if tool_name == "damage_cost_estimator":

        return {

            "damage_type":
                "Roof tile replacement",

            "affected_component":
                "roof"
        }

    # CONTRACTOR TOOL
    elif tool_name == "contractor_lookup":

        return {

            "trade_type":
                "roofing",

            "city_region":
                "London"
        }

    # REBUILD TOOL
    elif tool_name == "rebuild_cost_estimator":

        return {

            "property_type":
                "Detached House",

            "region":
                "South East"
        }

    # CLAIM TOOL
    elif tool_name == "claim_tracker":

        return {

            "claim_id":
                "CLM1001"
        }

    return {}


# ============================================================
# USER QUERY
# ============================================================

query = """
My roof tiles were damaged during a storm.
Can you estimate the repair costs?
"""


# ============================================================
# RETRIEVE RAG CONTEXT
# ============================================================

retrieved_context = retrieve_context(
    query,
    k=5
)

print("\nRETRIEVED CONTEXT:\n")

print(retrieved_context[:3000])


# ============================================================
# DETECT TOOL
# ============================================================

tool_name = detect_tool(query)

print("\nSELECTED TOOL:")
print(tool_name)


# ============================================================
# BUILD TOOL INPUT
# ============================================================

tool_input = build_tool_input(
    tool_name,
    query
)

print("\nTOOL INPUT:")
print(tool_input)


# ============================================================
# EXECUTE TOOL
# ============================================================

tool_result = dispatch_tool(
    tool_name,
    tool_input
)

print("\nTOOL RESULT:")
print(tool_result)


# ============================================================
# FINAL PROMPT
# ============================================================

prompt = f"""
You are a professional home insurance assistant.

Use BOTH:
1. Retrieved insurance documents
2. Tool outputs

to answer accurately.

==================================================
USER QUERY
==================================================

{query}

==================================================
RETRIEVED INSURANCE DOCUMENTS
==================================================

{retrieved_context}

==================================================
SELECTED TOOL
==================================================

{tool_name}

==================================================
TOOL RESULT
==================================================

{tool_result}

==================================================
INSTRUCTIONS
==================================================

- Answer professionally
- Use retrieved insurance context
- Use tool outputs when relevant
- Mention estimated costs clearly
- Keep response concise
- If unsure, say information unavailable
"""


# ============================================================
# GENERATE RESPONSE
# ============================================================

response = client.chat_completion(

    messages=[

        {
            "role": "system",
            "content":
                "You are an intelligent home insurance assistant."
        },

        {
            "role": "user",
            "content": prompt
        }
    ],

    max_tokens=512
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\nFINAL RESPONSE:\n")

print(
    response.choices[0].message.content
)