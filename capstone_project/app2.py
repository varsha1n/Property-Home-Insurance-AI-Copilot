import time
import streamlit as st
import os
from dotenv import load_dotenv
load_dotenv()

import os
os.environ["PATH"] += os.pathsep + r"C:/Program Files/Graphviz\bin"
from graphviz import Digraph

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
    "FAISS Vector Store", "Similarity Search Top 5",
    "Detect Tool", "Build Tool Input", "Dispatch Tool",
    "Damage Cost Estimator", "Contractor Lookup",
    "Rebuild Cost Estimator", "Claim Tracker",
    "Persistent Memory Load", "Persistent Memory Update",
    "Build Prompt", "LLM Response", "Backend Return", "Frontend Response"
]

def render_graph(active_nodes):
    dot = Digraph(format="png")
    dot.attr(bgcolor="#0E1117", rankdir="TB", splines="ortho")
    dot.attr("node", style="filled", fontname="Helvetica", fontsize="11", margin="0.2")
    dot.attr("edge", color="#444444", arrowsize="0.6")

    for name in NODE_NAMES:
        if name in active_nodes:
            dot.node(name, fillcolor="#00FFAA", fontcolor="#000000", color="#00FFAA")
        else:
            dot.node(name, fillcolor="#2E2E2E", fontcolor="#AAAAAA", color="#555555")

    for i in range(len(NODE_NAMES) - 1):
        dot.edge(NODE_NAMES[i], NODE_NAMES[i + 1])

    return dot.pipe()   # returns PNG bytes


# session state
if "active_nodes" not in st.session_state:
    st.session_state.active_nodes = []

query = st.text_input("Enter Insurance Query")

graph_slot = st.empty()

# always show graph
graph_slot.image(render_graph(st.session_state.active_nodes), use_container_width=True)

if st.button("Run Agentic RAG"):
    st.session_state.active_nodes = []

    # heavy work first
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

    # animate nodes — only the image slot updates
    steps = [
        "Frontend", "API Call", "Backend", "Ingest Data",
        "RecursiveCharacterTextSplitter", "HuggingFaceEmbeddings",
        "FAISS Vector Store", "Similarity Search Top 5",
        "Detect Tool", "Build Tool Input", "Dispatch Tool",
        selected_tool,
        "Persistent Memory Load", "Persistent Memory Update",
        "Build Prompt", "LLM Response", "Backend Return", "Frontend Response"
    ]

    for node in steps:
        if node not in st.session_state.active_nodes:
            st.session_state.active_nodes.append(node)
        graph_slot.image(render_graph(st.session_state.active_nodes), use_container_width=True)
        time.sleep(0.5)

    st.success("Done!")
    st.subheader("Answer")
    st.write(llm_answer)
    st.caption(f"Tool used: {selected_tool}")