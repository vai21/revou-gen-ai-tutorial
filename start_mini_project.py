import os
import uuid

import streamlit as st

import mini_project_4 as qa_agent


st.set_page_config(page_title="Milvus PDF Chat", page_icon="💬", layout="wide")
st.title("Milvus PDF Chat")
st.caption("Ask questions about your indexed PDF. Answers are generated from Milvus search context.")


if "messages" not in st.session_state:
    st.session_state.messages = []

if "conversation_log" not in st.session_state:
    st.session_state.conversation_log = []

if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"streamlit-{uuid.uuid4()}"


def build_langsmith_invoke_config(question: str, top_k: int):
    tracing_enabled = os.getenv("LANGSMITH_TRACING", "").lower() in {"1", "true", "yes"}
    has_api_key = bool(os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY"))
    if not (tracing_enabled and has_api_key):
        return None

    return {
        "run_name": "milvus_pdf_chat_graph",
        "tags": ["streamlit", "milvus", "pdf-chat", "ollama"],
        "metadata": {
            "app": "mini_project_5_7",
            "top_k": top_k,
            "question_length": len(question),
        },
        "configurable": {"thread_id": st.session_state.thread_id},
    }


@st.cache_resource
def get_graph(prompt):
    return qa_agent.build_graph(prompt)


def ask_agent(graph, question: str, top_k: int) -> str:
    invoke_config = build_langsmith_invoke_config(question, top_k)
    result = graph.invoke(
        {
            "question": question,
            "top_k": top_k,
            "search_result": "",
            "answer": "",
        },
        config=invoke_config,
    )
    return result.get("answer", "")


with st.sidebar:
    st.header("Conversation")
    top_k = st.number_input("Top K search", min_value=1, max_value=10, value=qa_agent.TOP_K, step=1)
    tracing_enabled = os.getenv("LANGSMITH_TRACING", "").lower() in {"1", "true", "yes"}
    has_api_key = bool(os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY"))
    if tracing_enabled and has_api_key:
        project_name = os.getenv("LANGSMITH_PROJECT", "default")
        st.caption(f"LangSmith tracing: ON ({project_name})")
    else:
        st.caption("LangSmith tracing: OFF")
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.session_state.conversation_log = []
        st.rerun()

    if st.session_state.conversation_log:
        st.divider()
        for i, item in enumerate(st.session_state.conversation_log, start=1):
            st.markdown(f"**Q{i}:** {item['question']}")
            st.markdown(f"**A{i}:** {item['answer']}")
            st.caption("---")
    else:
        st.info("No conversation yet.")


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


prompt = st.chat_input("Type your question about the PDF...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    graph = get_graph(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Searching Milvus and generating answer..."):
            answer = ask_agent(graph, prompt, int(top_k))
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.session_state.conversation_log.append({"question": prompt, "answer": answer})

