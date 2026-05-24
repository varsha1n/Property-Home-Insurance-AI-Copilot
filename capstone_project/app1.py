import time
import streamlit as st
import os

from dotenv import load_dotenv
load_dotenv()

from streamlit_agraph import agraph, Node, Edge, Config
from test import retrieve_context, detect_tool, build_tool_input, dispatch_tool
from huggingface_hub import InferenceClient

client = InferenceClient(
    model="meta-llama/Llama-3.1-8B-Instruct",
    token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
)

st.set_page_config(page_title="Agentic Insurance RAG", layout="wide")
st.title("Agentic Insurance RAG System")

NODE_NAMES = [
    "Frontend", "API Call", "Backend", "Ingest Data",
    "RecursiveCharacterTextSplitter", "HuggingFaceEmbeddings",
    "FAISS Vector Store", "Similarity Search Top 5", "Detect Tool",
    "Build Tool Input", "Dispatch Tool", "Damage Cost Estimator",
    "Contractor Lookup", "Rebuild Cost Estimator", "Claim Tracker",
    "Persistent Memory Load", "Persistent Memory Update",
    "Build Prompt", "LLM Response", "Backend Return", "Frontend Response"
]

# ── Session state defaults ──────────────────────────────────────────────────
for key, val in [
    ("active_nodes", []),
    ("pipeline_steps", []),   # queued node names to light up
    ("current_step", 0),
    ("running", False),
    ("result", None),
    ("selected_tool", None),
]:
    if key not in st.session_state:
        st.session_state[key] = val


# ── Graph builder ────────────────────────────────────────────────────────────
def build_graph(active_nodes=[]):
    nodes = [
        Node(
            id=name,
            label=name,
            size=28,
            shape="dot",
            color="#00FFAA" if name in active_nodes else "#2E2E2E"
        )
        for name in NODE_NAMES
    ]
    edges = [
        Edge(source=NODE_NAMES[i], target=NODE_NAMES[i + 1])
        for i in range(len(NODE_NAMES) - 1)
    ]
    config = Config(
        width="100%", height=700, directed=True,
        physics=True, hierarchical=False,
        nodeHighlightBehavior=True, highlightColor="#F7A7A6"
    )
    return nodes, edges, config


# ── Render graph (single call per rerun) ────────────────────────────────────
graph_placeholder = st.empty()

def render_graph():
    nodes, edges, config = build_graph(st.session_state.active_nodes)
    with graph_placeholder.container():
        agraph(nodes=nodes, edges=edges, config=config)


# ── Input + button ───────────────────────────────────────────────────────────
query = st.text_input("Enter Insurance Query")

if st.button("Run Agentic RAG"):
    # Reset everything and kick off the pipeline
    st.session_state.active_nodes  = []
    st.session_state.current_step  = 0
    st.session_state.result        = None
    st.session_state.selected_tool = None
    st.session_state.running       = True

    # ── Run the heavy work ONCE here (no node lighting during this) ──────────
    retrieved_context = retrieve_context(query, k=5)
    tool_name         = detect_tool(query)
    tool_input        = build_tool_input(tool_name, query)
    tool_result       = dispatch_tool(tool_name, tool_input)

    query_lower = query.lower()
    if any(w in query_lower for w in ["damage", "repair", "roof"]):
        selected_tool = "Damage Cost Estimator"
    elif any(w in query_lower for w in ["contractor", "roofing company"]):
        selected_tool = "Contractor Lookup"
    elif any(w in query_lower for w in ["rebuild", "reconstruction"]):
        selected_tool = "Rebuild Cost Estimator"
    else:
        selected_tool = tool_name

    prompt = f"""
You are a professional home insurance assistant.
Use BOTH retrieved insurance documents and tool outputs to answer accurately.

USER QUERY: {query}

RETRIEVED INSURANCE DOCUMENTS: {retrieved_context}

SELECTED TOOL: {tool_name}
TOOL RESULT: {tool_result}

Instructions:
- Answer professionally and concisely
- Use retrieved context and tool outputs
- Mention estimated costs clearly
- If unsure, say information unavailable
"""
    response = client.chat_completion(
        messages=[
            {"role": "system", "content": "You are an intelligent home insurance assistant."},
            {"role": "user",   "content": prompt}
        ],
        max_tokens=512
    )

    # Build the ordered node sequence to animate (include selected tool)
    base_steps = [
        "Frontend", "API Call", "Backend", "Ingest Data",
        "RecursiveCharacterTextSplitter", "HuggingFaceEmbeddings",
        "FAISS Vector Store", "Similarity Search Top 5",
        "Detect Tool", "Build Tool Input", "Dispatch Tool",
        selected_tool,
        "Persistent Memory Load", "Persistent Memory Update",
        "Build Prompt", "LLM Response", "Backend Return", "Frontend Response"
    ]
    st.session_state.pipeline_steps = base_steps
    st.session_state.selected_tool  = selected_tool
    st.session_state.result         = response.choices[0].message.content
    st.session_state.rerun_needed   = True
    st.rerun()


# ── Animation loop: advance one node per rerun ──────────────────────────────
if st.session_state.running:
    steps = st.session_state.pipeline_steps
    step  = st.session_state.current_step

    if step < len(steps):
        node = steps[step]
        if node not in st.session_state.active_nodes:
            st.session_state.active_nodes.append(node)

        render_graph()                        # ← single agraph call per rerun
        st.session_state.current_step += 1
        time.sleep(0.6)
        st.rerun()                            # trigger next step
    else:
        # All nodes lit — show result
        st.session_state.running = False
        render_graph()
        st.success("Pipeline Execution Complete")
        st.subheader(f"Final Response: {st.session_state.result}")
        st.subheader("Selected Tool")
        st.write(st.session_state.selected_tool)
else:
    render_graph()   # idle render (keeps graph visible)