import os
#os.environ["PATH"] += os.pathsep + r"C:\Program Files\Graphviz\bin"

from PIL import Image
Image.MAX_IMAGE_PIXELS = None   # remove the bomb limit

import time
import streamlit as st
from dotenv import load_dotenv
#load_dotenv()

from graphviz import Digraph
from test import retrieve_context, detect_tool, build_tool_input, dispatch_tool
from huggingface_hub import InferenceClient
from insurance_vector_db.vector_pipeline import ingest

os.getenv("HUGGINGFACEHUB_API_TOKEN")

import os

if not os.path.exists("insurance_vector_db/index.faiss"):
    # paste your existing ingest/embedding code here
    ingest()

client = InferenceClient(
    model="meta-llama/Llama-3.1-8B-Instruct",
    token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
)

st.set_page_config(page_title="Agentic Insurance RAG", layout="wide")
st.title("🛡️ Agentic Insurance RAG System")

NODE_NAMES = [
    "Frontend", "API Call", "Backend", "Ingest Data",
    "LangChain Document Loader",
    "RecursiveCharacterTextSplitter",
    "HuggingFaceEmbeddings",
    "FAISS Vector Store",
    "LangChain Retriever",
    "Similarity Search Top 5",
    "Detect Tool",
    "LangChain Tool Router",
    "Build Tool Input",
    "Dispatch Tool",
    "Damage Cost Estimator",
    "Contractor Lookup",
    "Rebuild Cost Estimator",
    "Claim Tracker",
    "LangChain Memory",
    "Persistent Memory Load",
    "Persistent Memory Update",
    "LangChain Prompt Template",
    "Build Prompt",
    "LLM Response",
    "Backend Return",
    "Frontend Response"
]

LANGCHAIN_NODES = {n for n in NODE_NAMES if "LangChain" in n}
TOOL_NODES = {
    "Damage Cost Estimator", "Contractor Lookup",
    "Rebuild Cost Estimator", "Claim Tracker"
}

def render_graph(active_nodes):
    dot = Digraph(format="png")
    dot.attr(
        bgcolor="#0E1117",
        rankdir="LR",
        splines="polyline",
        dpi="100",           # safe dpi
        nodesep="1.2",
        ranksep="2.5"
    )
    dot.attr("node",
        style="filled,rounded",
        fontname="Helvetica Bold",
        fontsize="35",
        margin="0.8,0.5",
        width="5.5",
        height="1.4",
        shape="box",
        penwidth="2.5"
    )
    dot.attr("edge", color="#666666", arrowsize="1.5", penwidth="2.0")

    rows = [NODE_NAMES[i:i+3] for i in range(0, len(NODE_NAMES), 3)]

    for name in NODE_NAMES:
        active = name in active_nodes
        if name in LANGCHAIN_NODES:
            dot.node(name,
                fillcolor="#FF6B35" if active else "#4A1F0E",
                fontcolor="#FFFFFF" if active else "#FF6B35",
                color="#FF6B35")
        elif name in TOOL_NODES:
            dot.node(name,
                fillcolor="#A855F7" if active else "#2D1B4E",
                fontcolor="#FFFFFF" if active else "#A855F7",
                color="#A855F7")
        else:
            dot.node(name,
                fillcolor="#00FFAA" if active else "#1E1E1E",
                fontcolor="#000000" if active else "#AAAAAA",
                color="#00FFAA" if active else "#444444")

    for row in rows:
        with dot.subgraph() as s:
            s.attr(rank="same")
            for name in row:
                s.node(name)

    for i in range(len(NODE_NAMES) - 1):
        a = NODE_NAMES[i]
        b = NODE_NAMES[i + 1]
        if a in active_nodes and b in active_nodes:
            dot.edge(a, b, color="#00FFAA", penwidth="3.0")
        else:
            dot.edge(a, b, color="#444444", penwidth="2.0")

    return dot.pipe()


if "active_nodes" not in st.session_state:
    st.session_state.active_nodes = []



query = st.text_input("Enter Insurance Query")

graph_slot = st.empty()
graph_slot.image(render_graph(st.session_state.active_nodes), use_container_width=True)

if st.button("🚀 Run Agentic RAG"):
    st.session_state.active_nodes = []

    with st.spinner("Running pipeline..."):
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
USER QUERY: {query}
RETRIEVED DOCUMENTS: {retrieved_context}
TOOL: {tool_name} | RESULT: {tool_result}
Answer professionally, cite costs clearly, be concise.
"""
    with st.spinner("Calling LLM..."):
        response = client.chat_completion(
            messages=[
                {"role": "system", "content": "You are an intelligent home insurance assistant."},
                {"role": "user",   "content": prompt}
            ],
            max_tokens=512
        )

    llm_answer = response.choices[0].message.content

    steps = [
        "Frontend", "API Call", "Backend", "Ingest Data",
        "LangChain Document Loader",
        "RecursiveCharacterTextSplitter",
        "HuggingFaceEmbeddings",
        "FAISS Vector Store",
        "LangChain Retriever",
        "Similarity Search Top 5",
        "Detect Tool",
        "LangChain Tool Router",
        "Build Tool Input",
        "Dispatch Tool",
        selected_tool,
        "LangChain Memory",
        "Persistent Memory Load",
        "Persistent Memory Update",
        "LangChain Prompt Template",
        "Build Prompt",
        "LLM Response",
        "Backend Return",
        "Frontend Response"
    ]

    for node in steps:
        if node not in st.session_state.active_nodes:
            st.session_state.active_nodes.append(node)
        graph_slot.image(render_graph(st.session_state.active_nodes), use_container_width=True)
        time.sleep(0.5)

    st.success("✅ Pipeline Complete!")
    st.subheader("📋 Answer")
    st.write(llm_answer)
    st.caption(f"🔧 Tool used: **{selected_tool}**")