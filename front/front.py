from langchain_core.messages import AIMessage, HumanMessage
import json
import streamlit as st
from langchain.callbacks.manager import tracing_v2_enabled

from back.rag.backend import init_database, get_response

# Optional import for semantic search (Postgres + SentenceTransformers)
try:
    from back.semantic.search import semantic_search  # type: ignore
except Exception:
    semantic_search = None  # Fallback if module not importable


if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        AIMessage(content="Hello! I'm a SQL assistant. Ask me anything about your database."),
    ]

st.set_page_config(page_title="Unified Search UI", page_icon=":mag:")

st.title("Unified Search UI (RAG | Agentic | Semantic)")

with st.sidebar:
    st.subheader("Search Approach")
    mode = st.selectbox("Choose approach", ["RAG", "Agentic", "Semantic"], index=0)

for message in st.session_state.chat_history:
    if isinstance(message, AIMessage):
        with st.chat_message("AI"):
            st.markdown(message.content)
    elif isinstance(message, HumanMessage):
        with st.chat_message("Human"):
            st.markdown(message.content)

user_query = st.chat_input("Type a message...")
if user_query is not None and user_query.strip() != "":
    st.session_state.chat_history.append(HumanMessage(content=user_query))

    with st.chat_message("Human"):
        st.markdown(user_query)

    with st.chat_message("AI"):
        if mode == "RAG":
            with st.spinner("Searching (RAG)..."):
                # Load database URL from environment
                import os
                db_url = os.environ.get("DATABASE_URL", "")
                db = init_database(db_url)
                response = get_response(
                    user_query, db, st.session_state.chat_history
                )
                st.markdown(response)
        elif mode == "Semantic":
            if semantic_search is None:
                st.error("Semantic module not available. Ensure back/semantic is on PYTHONPATH.")
                response = ""
            else:
                with st.spinner("Searching (semantic)..."):
                    # Load database URL from environment
                    import os
                    db_url = os.environ.get("DATABASE_URL", "")
                    results = semantic_search(
                        query=user_query,
                        top_k=10,  # Fixed default
                        database_url=db_url,
                    )
                if not results:
                    response = "No results found."
                    st.markdown(response)
                else:
                    # Render a compact list
                    lines = [
                        f"- **{r.get('name', 'Unknown')}** (score: {r.get('score', 0):.3f})"
                        for r in results
                    ]
                    response = "\n".join(lines)
                    st.markdown(response)
        else:
            st.info("Agentic mode: use separate service/UI.")
            response = "Agentic mode: use separate service/UI."

    if response:
        st.session_state.chat_history.append(AIMessage(content=response))


