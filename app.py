# app.py
"""
SecondSelf — AI-Powered Second Brain Web Application (Streamlit)
Features:
- Brain Graph Visualization (vis-network force-directed graph)
- RAG Q&A Oracle (BGE + Groq JSON mode)
- Sidebar Statistics & Quick Capture
- On-demand Graph Rebuilding
"""

import json
from pathlib import Path
import frontmatter
import streamlit as st

from ask import ask
from build_graph import build_edges, build_nodes, export_graph
from capture import capture
from classify import classify
from link import run_linking
from config import GRAPH_PATH, PARA_CATEGORIES, RAW_DIR, TMPL_DIR, WIKI_DIR

# ── Page Config ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="SecondSelf — Your AI Second Brain",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Helper Functions for Statistics & Captures ────────────────────────
def get_stats():
    """Compute statistics for wiki notes, raw captures, and PARA category counts."""
    wiki_notes = list(WIKI_DIR.rglob("*.md"))
    raw_captures = list(RAW_DIR.glob("*.md"))

    cat_counts = {cat: 0 for cat in PARA_CATEGORIES}
    for note_path in wiki_notes:
        try:
            post = frontmatter.load(str(note_path))
            cat = post.get("category", "Archives")
            if cat in cat_counts:
                cat_counts[cat] += 1
            else:
                cat_counts["Archives"] += 1
        except Exception:
            cat_counts["Archives"] += 1

    return {
        "wiki_notes": len(wiki_notes),
        "raw_captures": len(raw_captures),
        "categories": cat_counts,
    }


def get_recent_captures(limit: int = 5):
    """Retrieve last N captured raw notes sorted by modification time."""
    captures = list(RAW_DIR.glob("*.md"))
    captures.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    recent = []
    for p in captures[:limit]:
        try:
            post = frontmatter.load(str(p))
            recent.append(
                {
                    "id": post.get("id", p.stem),
                    "type": post.get("type", "note"),
                    "timestamp": post.get("timestamp", "")[:10],
                    "content": (post.content or "").strip()[:40],
                }
            )
        except Exception:
            continue
    return recent


# ── Sidebar ───────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🧠 SecondSelf")
    st.caption("AI-Powered Knowledge Base")

    stats = get_stats()

    col1, col2 = st.columns(2)
    col1.metric("Wiki Notes", stats["wiki_notes"])
    col2.metric("Raw Captures", stats["raw_captures"])

    with st.expander("📊 PARA Category Breakdown", expanded=False):
        for cat, count in stats["categories"].items():
            st.write(f"• **{cat}**: {count}")

    st.markdown("---")
    st.subheader("⚡ Quick Capture")

    with st.form("quick_capture_form", clear_on_submit=True):
        capture_input = st.text_area(
            "Note, URL, or File Path",
            placeholder="Type anything to capture into your brain...",
            height=90,
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button("💾 Capture Note", type="primary", use_container_width=True)

        if submitted and capture_input.strip():
            with st.spinner("Capturing..."):
                raw_file = capture(capture_input.strip(), source="ui")
                try:
                    wiki_file = classify(raw_file)
                    run_linking()
                    export_graph(build_nodes(), build_edges())
                    st.success(f"Captured & classified to {wiki_file.parent.name}!")
                except Exception as ex:
                    st.warning(f"Captured to raw/! (Auto-classify deferred: {ex})")

    st.markdown("---")
    if st.button("🔄 Rebuild Graph Data", use_container_width=True):
        with st.spinner("Rebuilding knowledge graph..."):
            export_graph(build_nodes(), build_edges())
        st.success("Graph rebuilt successfully!")

    st.markdown("---")
    st.subheader("🕒 Recent Captures")
    recent = get_recent_captures(5)
    if recent:
        for r in recent:
            st.markdown(
                f"<div style='font-size:12px; margin-bottom:6px; color:#cbd5e1;'>"
                f"📄 <b>{r['type']}</b> · <span style='color:#94a3b8;'>{r['timestamp']}</span><br/>"
                f"<span style='color:#94a3b8;'>{r['content']}...</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
    else:
        st.caption("No captures yet.")


def render_graph_component():
    """Render the vis-network graph component."""
    if not GRAPH_PATH.exists():
        st.warning("No graph.json found. Click 'Rebuild Graph Data' in the sidebar.")
    else:
        try:
            graph_data = json.loads(GRAPH_PATH.read_text(encoding="utf-8"))
            template_path = TMPL_DIR / "graph.html"

            if template_path.exists():
                template = template_path.read_text(encoding="utf-8")
                graph_html = template.replace("/*GRAPH_JSON*/null", json.dumps(graph_data))
                st.components.v1.html(graph_html, height=620, scrolling=False)

                meta = graph_data.get("metadata", {})
                st.caption(
                    f"Showing {meta.get('total_nodes', 0)} notes and "
                    f"{meta.get('total_edges', 0)} semantic links."
                )
            else:
                st.error("graph.html template not found in templates directory.")
        except Exception as e:
            st.error(f"Failed to render graph: {e}")


# ── Main Content Area ─────────────────────────────────────────────────
st.markdown(
    "<h1 style='text-align: center; font-weight: bold; margin-bottom: 4px;'>Second Brain</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='text-align: center; color: #94a3b8; margin-bottom: 24px;'>Query your notes using semantic vector search and AI synthesis.</p>",
    unsafe_allow_html=True,
)

with st.form("ask_form"):
    question = st.text_input(
        "Your Question:",
        placeholder="Type a question to ask your brain (e.g. What notes do I have about climate or water?)...",
        label_visibility="collapsed",
    )
    ask_button = st.form_submit_button("🔍 Ask Oracle", type="primary", use_container_width=True)

if ask_button and question.strip():
    with st.spinner("Searching your brain notes and synthesizing answer..."):
        try:
            res = ask(question.strip())

            st.markdown("### Answer")
            st.markdown(res["answer"])

            conf = res.get("confidence", "low").lower()
            if conf == "high":
                st.markdown("#### Confidence: :green[🟢 High Confidence]")
            elif conf == "medium":
                st.markdown("#### Confidence: :orange[🟡 Medium Confidence]")
            else:
                st.markdown("#### Confidence: :red[🔴 Low Confidence]")

            sources = res.get("sources", [])
            if sources:
                st.markdown("#### Source Note IDs")
                st.code("\n".join(f"• {s}" for s in sources), language="text")

            retrieved = res.get("retrieved_notes", [])
            if retrieved:
                with st.expander("📖 View Retrieved Reference Passages", expanded=False):
                    for note in retrieved:
                        st.markdown(
                            f"**[{note['category']}] {note['summary']}** "
                            f"*(similarity: {note['similarity']*100:.1f}%)*\n\n"
                            f"> {note['content'][:300]}...\n"
                        )
        except FileNotFoundError as fnf:
            st.error(f"File not found error: {fnf}")
        except Exception as ex:
            st.error(f"Failed to answer question: {ex}")

st.markdown("---")
st.subheader("🧠 Knowledge Graph")
render_graph_component()
