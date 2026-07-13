import streamlit as st

from agent_engine import MAX_ITERATIONS, AgenticRAGEngine

st.set_page_config(page_title="Self-Correcting Agentic RAG Platform", page_icon="🧠", layout="wide")

if "engine" not in st.session_state:
    st.session_state.engine = None
if "engine_key_hash" not in st.session_state:
    st.session_state.engine_key_hash = None
if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.title("🔑 Configuration")
    api_key = st.text_input(
        "Google AI Studio API Key",
        type="password",
        placeholder="AIza...",
        help="Get a free key at https://aistudio.google.com/app/apikey",
    )
    st.markdown("---")
    st.markdown(
        "**Architecture**\n\n"
        "- Router → Vectorstore / Web Search\n"
        "- Document Relevance Grader\n"
        "- Hallucination Critic\n"
        "- Query Refinement Loop\n"
        f"- Max self-correction loops: {MAX_ITERATIONS}"
    )
    st.markdown("---")
    st.caption(
        "This app uses an ephemeral, in-memory ChromaDB index seeded with sample technical "
        "documentation. No data is persisted between sessions."
    )
    if st.button("Reset Session", use_container_width=True):
        st.session_state.engine = None
        st.session_state.engine_key_hash = None
        st.session_state.history = []
        st.rerun()

st.title("🧠 Self-Correcting Agentic RAG Platform")
st.markdown(
    "Ask a question below. The agent will route your query, retrieve and grade context, "
    "generate a grounded answer, critique itself for hallucinations, and self-correct up to "
    f"{MAX_ITERATIONS} times before responding."
)

if not api_key:
    st.info("Enter your Google AI Studio API key in the sidebar to activate the agent.", icon="🔐")
    st.stop()

key_hash = hash(api_key)
if st.session_state.engine is None or st.session_state.engine_key_hash != key_hash:
    with st.spinner("Initializing agent engine and seeding in-memory vector index..."):
        try:
            st.session_state.engine = AgenticRAGEngine(api_key=api_key)
            st.session_state.engine_key_hash = key_hash
        except Exception as exc:
            st.error(f"Failed to initialize the agent engine: {exc}")
            st.stop()

question = st.text_area(
    "Your question",
    placeholder="e.g. How accurate was the VGG16-based leukemia detection model on validation data?",
    height=100,
)

run_clicked = st.button("Run Agent", type="primary")

if run_clicked:
    if not question.strip():
        st.warning("Please enter a question before running the agent.")
    else:
        with st.spinner("Executing agentic graph: routing, retrieving, grading, generating, critiquing..."):
            try:
                result_state = st.session_state.engine.run(question.strip())
                st.session_state.history.append(result_state)
            except Exception as exc:
                st.error(f"Agent execution failed: {exc}")

if st.session_state.history:
    latest = st.session_state.history[-1]
    col_answer, col_audit = st.columns([3, 2], gap="large")

    with col_answer:
        st.subheader("✅ Final Answer")
        st.markdown(latest.get("generation", "No generation was produced."))
        st.caption(
            f"Self-correction loops used: {latest.get('iteration_count', 0)} / {MAX_ITERATIONS} · "
            f"Final source: {latest.get('last_source', 'n/a')}"
        )
        with st.expander("Retrieved / grounding context used for this answer"):
            documents = latest.get("documents", [])
            if documents:
                for i, doc in enumerate(documents, start=1):
                    st.markdown(f"**Chunk {i}:** {doc}")
            else:
                st.markdown("No grounding context was retained for the final answer.")

    with col_audit:
        st.subheader("🛰️ Telemetric Audit Log")
        with st.expander("Full node execution trace", expanded=True):
            audit_log = latest.get("audit_log", [])
            for i, entry in enumerate(audit_log, start=1):
                st.markdown(f"`Step {i}` {entry}")

    if len(st.session_state.history) > 1:
        st.markdown("---")
        st.subheader("📜 Session History")
        for idx, past_state in enumerate(reversed(st.session_state.history[:-1]), start=1):
            run_number = len(st.session_state.history) - idx
            with st.expander(f"Previous run #{run_number}: {past_state.get('original_question', '')}"):
                st.markdown(past_state.get("generation", ""))
else:
    st.markdown("---")
    st.caption("No queries executed yet in this session.")