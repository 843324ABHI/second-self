"""
Streamlit User Interface (app.py) for the Second Brain.
Phase 4.2: Presentation & Query Layer.
"""

import json
import os
from pathlib import Path

import streamlit as st
from streamlit_agraph import agraph, Node, Edge, Config

from ask import answer_query

# --- Configuration & Setup ---
ROOT_DIR = Path(__file__).resolve().parent.parent
WIKI_DIR = ROOT_DIR / "wiki"
GRAPH_FILE = ROOT_DIR / "graph.json"

st.set_page_config(
    page_title="Second Brain",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a premium feel
st.markdown("""
<style>
    .stApp {
        background-color: #0f1115;
        color: #e6e6e6;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 20px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: transparent;
        border-radius: 4px;
        color: #a0a0a0;
        font-size: 16px;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        color: #ffffff;
        background-color: #1a1c23;
        border-bottom: 3px solid #6366f1;
    }
    h1, h2, h3 {
        color: #ffffff;
    }
    .source-card {
        background-color: #1a1c23;
        padding: 15px;
        border-radius: 8px;
        margin-bottom: 10px;
        border-left: 4px solid #6366f1;
        font-size: 14px;
    }
    .chat-bubble-user {
        background-color: #2e313d;
        padding: 15px;
        border-radius: 8px 8px 0px 8px;
        margin-bottom: 20px;
        color: #ffffff;
    }
    .chat-bubble-ai {
        background-color: #1a1c23;
        padding: 15px;
        border-radius: 8px 8px 8px 0px;
        margin-bottom: 20px;
        color: #d1d5db;
        border: 1px solid #2e313d;
    }
</style>
""", unsafe_allow_html=True)

st.title("🧠 Second Brain")
st.markdown("Explore your knowledge graph or consult the Oracle.")

# --- Load Graph Data ---
@st.cache_data
def load_graph_data():
    if not GRAPH_FILE.exists():
        return None
    with open(GRAPH_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

graph_data = load_graph_data()

# --- Tabs ---
tab1, tab2 = st.tabs(["🌌 Knowledge Graph", "🔮 The Oracle (RAG Chat)"])

with tab1:
    st.header("Interactive Knowledge Graph")
    if graph_data:
        nodes = []
        edges = []
        
        # Color palette for groups
        group_colors = {
            "Projects": "#f87171",  # Red
            "Areas": "#60a5fa",     # Blue
            "Resources": "#34d399", # Green
            "Archives": "#9ca3af"   # Gray
        }
        
        for n in graph_data.get("nodes", []):
            group = n.get("group", "Archives")
            color = group_colors.get(group, "#ffffff")
            tags = ", ".join(n.get("tags", []))
            
            nodes.append(Node(
                id=n["id"],
                label=n["label"],
                title=f"Group: {group}\nTags: {tags}",
                shape="dot",
                size=25,
                color=color,
                font={"color": "white"}
            ))
            
        for e in graph_data.get("edges", []):
            edges.append(Edge(
                source=e["source"],
                target=e["target"],
                color="#4b5563"
            ))
            
        config = Config(
            width="100%",
            height=700,
            directed=True, 
            physics=True, 
            hierarchical=False,
            nodeHighlightBehavior=True,
            highlightColor="#F7A7A6",
            collapsible=False
        )
        
        return_value = agraph(nodes=nodes, edges=edges, config=config)
    else:
        st.warning("Graph data not found. Run `python src/build_graph.py` first.")

with tab2:
    st.header("Ask your Second Brain")
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
        
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(f'<div class="chat-bubble-user"><strong>You:</strong><br>{msg["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="chat-bubble-ai"><strong>Oracle:</strong><br>{msg["content"]}</div>', unsafe_allow_html=True)
            if "sources" in msg and msg["sources"]:
                st.markdown("**Sources:**")
                for s in msg["sources"]:
                    st.markdown(f'<div class="source-card"><strong>{s["title"]}</strong> ({s["score"]}% match)<br><small>{s["file"]}</small></div>', unsafe_allow_html=True)

    # Chat input
    if query := st.chat_input("Ask a question about your notes..."):
        # Display user message
        st.markdown(f'<div class="chat-bubble-user"><strong>You:</strong><br>{query}</div>', unsafe_allow_html=True)
        st.session_state.messages.append({"role": "user", "content": query})
        
        with st.spinner("Consulting the Oracle..."):
            try:
                answer, top_results = answer_query(query, wiki_dir=WIKI_DIR)
                
                # Format sources for UI
                sources = []
                for res in top_results:
                    title = res["post"].get("title", res["file"].stem)
                    sources.append({
                        "title": title,
                        "file": res["file"].name,
                        "score": int(res["score"] * 100)
                    })
                
                # Display AI message
                st.markdown(f'<div class="chat-bubble-ai"><strong>Oracle:</strong><br>{answer}</div>', unsafe_allow_html=True)
                st.markdown("**Sources:**")
                for s in sources:
                    st.markdown(f'<div class="source-card"><strong>{s["title"]}</strong> ({s["score"]}% match)<br><small>{s["file"]}</small></div>', unsafe_allow_html=True)
                
                # Save to history
                st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
                
            except Exception as e:
                st.error(f"Error querying the Oracle: {e}")
