import os
from typing import Optional, TypedDict

from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph
from pymilvus import Collection, utility, connections

import mini_project_1_3 as search_app


load_dotenv()

USE_LOCAL = os.getenv("USE_LOCAL", "true").lower() == "true"
MILVUS_HOST = os.getenv("MILVUS_HOST", "localhost")
MILVUS_PORT = os.getenv("MILVUS_PORT", "19530")

# =========================
# 1️⃣ Connect to Milvus
# =========================
COLLECTION_NAME = "pdf_semantic_search"
connections.connect("default", host=MILVUS_HOST, port=MILVUS_PORT)


TOP_K = int(os.getenv("TOP_K", "3"))

# =========================
# 2️⃣ Embedding Setup
# =========================
if USE_LOCAL:
    import ollama

    def embed_text(text):
        response = ollama.embeddings(
            model="nomic-embed-text",
            prompt=text
        )
        return response["embedding"]
else:
    from openai import OpenAI
    client = OpenAI()

    def embed_text(text):
        response = client.embeddings.create(
            model="text-embedding-3-small",
            input=text
        )
        return response.data[0].embedding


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
        "Answer in concise Bahasa Indonesia based on received context. "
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
            options={"temperature": 0.8},
        )
        return response["message"]["content"]

    raise ValueError(
        "No answer model configured. Set OPENAI_API_KEY or OLLAMA_CHAT_MODEL in .env."
    )


def build_graph(query):
    """LangGraph pipeline: retrieve context from Milvus, then answer."""
    collection = get_collection()

    def run_search(state: GraphState):
        results = search(collection, query)
        print(f"semantic search {results} {query}")
        result = ''
        for hit in results:
            print(f"Page: {hit.entity.get('page')}")
            print(hit.entity.get("content")[:1000])
            print("-" * 50)
            result += f"Page: {hit.entity.get('page')}\n"
            result += hit.entity.get("content")[:1000]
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

def search(collection, query, top_k=3):

    query_vector = embed_text(query)

    search_params = {
        "metric_type": "L2",
        "params": {"nprobe": 10},
    }

    results = collection.search(
        data=[query_vector],
        anns_field="embedding",
        param=search_params,
        limit=top_k,
        output_fields=["page", "content"]
    )

    return results[0]

def run_agent():
    collection = get_collection()
    if collection is None:
        print(
            "Collection not found. Run mini_project_1_3.py first to index the PDF "
            "and create the Milvus collection."
        )
        return

    print("LangGraph Milvus QA ready. Ask question (type 'exit' to quit).")
    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() == "exit":
            print("Goodbye.")
            break
        if not user_input:
            continue

        results = search(collection, user_input)
        print("\nTop Results:\n")
        for hit in results:
            print(f"Page: {hit.entity.get('page')}")
            print(hit.entity.get("content")[:500])
            print("-" * 50)


if __name__ == "__main__":
    run_agent()
