import os
from typing import Optional, TypedDict

from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph
from pymilvus import Collection, utility

import mini_project_1_3 as search_app


load_dotenv()


TOP_K = int(os.getenv("TOP_K", "3"))


def get_collection() -> Optional[Collection]:
    """Load existing Milvus collection created by mini_project_1_3.py."""
    if not utility.has_collection(search_app.COLLECTION_NAME):
        return None

    collection = Collection(search_app.COLLECTION_NAME)
    collection.load()
    return collection


def semantic_pdf_search(query: str, top_k: int = 3) -> str:
    """Search indexed PDF content in Milvus using semantic similarity."""
    collection = get_collection()
    if collection is None:
        return (
            "Collection not found. Run mini_project_1_3.py first to index the PDF "
            "and create the Milvus collection."
        )

    hits = search_app.search(collection, query, top_k=top_k)
    if not hits:
        return "No relevant content found."

    lines = []
    for i, hit in enumerate(hits, start=1):
        page = hit.entity.get("page")
        content = hit.entity.get("content", "")
        distance = getattr(hit, "distance", None)
        score_text = f"{distance:.4f}" if isinstance(distance, (int, float)) else "n/a"
        snippet = content[:400].replace("\n", " ").strip()
        lines.append(
            f"{i}. Page {page} | Distance: {score_text}\n"
            f"   Snippet: {snippet}"
        )

    return "\n".join(lines)


class GraphState(TypedDict):
    question: str
    top_k: int
    search_result: str
    answer: str


def answer_with_llm(question: str, search_context: str) -> str:
    """Generate final answer using either OpenAI or Ollama."""
    system_prompt = (
        "You are a helpful assistant answering questions from PDF search results. "
  
    )
    user_prompt = (
        f"Question:\n{question}\n\n"
        f"Context from Milvus semantic search:\n{search_context}\n\n"
        "Answer in concise Bahasa Indonesia. "
        "If possible, mention the page number(s) referenced in context."
    )

    openai_api_key = os.getenv("OPENAI_API_KEY")
    if openai_api_key:
        from openai import OpenAI

        client = OpenAI()
        response = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            temperature=0.2,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.choices[0].message.content or ""

    ollama_model = os.getenv("OLLAMA_CHAT_MODEL")
    if ollama_model:
        import ollama

        response = ollama.chat(
            model=ollama_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            options={"temperature": 0.2},
        )
        return response["message"]["content"]

    raise ValueError(
        "No answer model configured. Set OPENAI_API_KEY or OLLAMA_CHAT_MODEL in .env."
    )


def build_graph():
    """LangGraph pipeline: retrieve context from Milvus, then answer."""

    def run_search(state: GraphState):
        result = semantic_pdf_search(state["question"], top_k=state["top_k"])
        return {"search_result": result}

    def run_answer(state: GraphState):
        try:
            answer = answer_with_llm(state["question"], state["search_result"])
        except Exception as exc:
            answer = (
                "I found relevant context from Milvus, but failed to generate final answer "
                f"from the chat model: {exc}\n\n"
                f"Search context:\n{state['search_result']}"
            )
        return {"answer": answer}

    graph = StateGraph(GraphState)
    graph.add_node("search_node", run_search)
    graph.add_node("answer_node", run_answer)
    graph.add_edge(START, "search_node")
    graph.add_edge("search_node", "answer_node")
    graph.add_edge("answer_node", END)
    return graph.compile()


def run_agent():
    agent = build_graph()

    print("LangGraph Milvus QA ready. Ask question (type 'exit' to quit).")
    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() == "exit":
            print("Goodbye.")
            break
        if not user_input:
            continue

        result = agent.invoke(
            {
                "question": user_input,
                "top_k": TOP_K,
                "search_result": "",
                "answer": "",
            }
        )
        print(f"\nAgent: {result['answer']}")


if __name__ == "__main__":
    run_agent()
