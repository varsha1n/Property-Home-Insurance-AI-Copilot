import time
import streamlit as st
import os

from dotenv import load_dotenv
#load_dotenv()

from streamlit_agraph import (
    agraph,
    Node,
    Edge,
    Config
)
from test import retrieve_context,detect_tool,build_tool_input,dispatch_tool
from huggingface_hub import InferenceClient

client = InferenceClient(

    model="meta-llama/Llama-3.1-8B-Instruct",

    token=os.getenv(
        "HUGGINGFACEHUB_API_TOKEN"
    )
)

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Agentic Insurance RAG",
    layout="wide"
)

st.title("Agentic Insurance RAG System")


# ============================================================
# NODE DEFINITIONS
# ============================================================

NODE_NAMES = [

    "Frontend",

    "API Call",

    "Backend",

    "Ingest Data",

    "RecursiveCharacterTextSplitter",

    "HuggingFaceEmbeddings",

    "FAISS Vector Store",

    "Similarity Search Top 5",

    "Detect Tool",

    "Build Tool Input",

    "Dispatch Tool",

    "Damage Cost Estimator",

    "Contractor Lookup",

    "Rebuild Cost Estimator",

    "Claim Tracker",

    "Persistent Memory Load",

    "Persistent Memory Update",

    "Build Prompt",

    "LLM Response",

    "Backend Return",

    "Frontend Response"
]


# ============================================================
# SESSION STATE
# ============================================================

if "active_nodes" not in st.session_state:

    st.session_state.active_nodes = []


# ============================================================
# BUILD GRAPH
# ============================================================


def build_graph(active_nodes=[]):

    nodes = []

    for node_name in NODE_NAMES:

        active = node_name in active_nodes

        nodes.append(
            Node(
                id=node_name,
                label=node_name,
                size=28,
                shape="dot",
                color="#00FFAA" if active else "#2E2E2E"
            )
        )

    edges = []

    for i in range(len(NODE_NAMES) - 1):

        edges.append(
            Edge(
                source=NODE_NAMES[i],
                target=NODE_NAMES[i + 1]
            )
        )

    config = Config(
        width="100%",
        height=700,
        directed=True,
        physics=True,
        hierarchical=False,
        nodeHighlightBehavior=True,
        highlightColor="#F7A7A6"
    )

    return nodes, edges, config


# ============================================================
# GRAPH PLACEHOLDER
# ============================================================

graph_placeholder = st.empty()


# ============================================================
# UPDATE GRAPH FUNCTION
# ============================================================


def activate_node(node_name):

    if node_name not in st.session_state.active_nodes:

        st.session_state.active_nodes.append(node_name)

    nodes, edges, config = build_graph(
        st.session_state.active_nodes
    )

    with graph_placeholder.container():

        agraph(
            nodes=nodes,
            edges=edges,
            config=config
        )

    time.sleep(0.6)


# ============================================================
# USER INPUT
# ============================================================

query = st.text_input(
    "Enter Insurance Query"
)


# ============================================================
# RUN PIPELINE
# ============================================================

if st.button("Run Agentic RAG"):

    st.session_state.active_nodes = []

    # ========================================================
    # EXECUTION FLOW
    # ========================================================

    activate_node("Frontend")

    activate_node("API Call")

    activate_node("Backend")

    activate_node("Ingest Data")

    activate_node("RecursiveCharacterTextSplitter")

    activate_node("HuggingFaceEmbeddings")

    activate_node("FAISS Vector Store")

    activate_node("Similarity Search Top 5")

    retrieved_context = retrieve_context(
    query,
    k=5
)

    activate_node("Detect Tool")
    tool_name = detect_tool(query)

    activate_node("Build Tool Input")
    tool_input = build_tool_input(
    tool_name,
    query
)

    activate_node("Dispatch Tool")
    tool_result = dispatch_tool(
    tool_name,
    tool_input
)

    # ========================================================
    # TOOL SELECTION LOGIC
    # ========================================================

    query_lower = query.lower()

    selected_tool = tool_name

    if any(word in query_lower for word in [
        "damage",
        "repair",
        "roof"
    ]):

        selected_tool = "Damage Cost Estimator"

    elif any(word in query_lower for word in [
        "contractor",
        "roofing company"
    ]):

        selected_tool = "Contractor Lookup"

    elif any(word in query_lower for word in [
        "rebuild",
        "reconstruction"
    ]):

        selected_tool = "Rebuild Cost Estimator"

    elif any(word in query_lower for word in [
        "claim",
        "status"
    ]):

        selected_tool = tool_name
        

    # ========================================================
    # LIGHT UP SELECTED TOOL
    # ========================================================

    if selected_tool:

        activate_node(selected_tool)

    # ========================================================
    # MEMORY
    # ========================================================

    activate_node("Persistent Memory Load")

    activate_node("Persistent Memory Update")

    # ========================================================
    # PROMPT + RESPONSE
    # ========================================================

    activate_node("Build Prompt")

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


    activate_node("LLM Response")

    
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

    activate_node("Backend Return")

    activate_node("Frontend Response")

    

    # ========================================================
    # FINAL OUTPUT
    # ========================================================

    st.success("Pipeline Execution Complete")

    st.subheader(f"Final Response : {response.choices[0].message.content}")

    st.write(
        f"Processed insurance query: {query}"
    )

    st.subheader("Selected Tool")

    st.write(selected_tool)
