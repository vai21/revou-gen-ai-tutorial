import os
import fitz
import numpy as np
from dotenv import load_dotenv
from pymilvus import (
    connections,
    Collection,
    FieldSchema,
    CollectionSchema,
    DataType,
    utility
)

load_dotenv()

USE_LOCAL = os.getenv("USE_LOCAL", "true").lower() == "true"
MILVUS_HOST = os.getenv("MILVUS_HOST", "localhost")
MILVUS_PORT = os.getenv("MILVUS_PORT", "19530")

# =========================
# 1️⃣ Connect to Milvus
# =========================
COLLECTION_NAME = "pdf_semantic_search"
connections.connect("default", host=MILVUS_HOST, port=MILVUS_PORT)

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


# =========================
# 3️⃣ PDF Extraction
# =========================
def extract_pdf_text(file_path):
    doc = fitz.open(file_path)
    pages = []

    for page_num, page in enumerate(doc):
        text = page.get_text("text")
        if text.strip():
            pages.append((page_num + 1, text.strip()))

    doc.close()
    return pages


# =========================
# 4️⃣ Chunking
# =========================
def chunk_text(text, chunk_size=800, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


# =========================
# 5️⃣ Create Milvus Collection
# =========================
def create_collection(dim):

    if utility.has_collection(COLLECTION_NAME):
        utility.drop_collection(COLLECTION_NAME)

    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="page", dtype=DataType.INT64),
        FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=5000),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=dim),
    ]

    schema = CollectionSchema(fields)
    collection = Collection(COLLECTION_NAME, schema)

    index_params = {
        "metric_type": "L2",
        "index_type": "IVF_FLAT",
        "params": {"nlist": 128},
    }

    collection.create_index("embedding", index_params)
    return collection


# =========================
# 6️⃣ Insert Data
# =========================
def insert_documents(collection, documents):

    pages = []
    contents = []
    embeddings = []

    for doc in documents:
        pages.append(doc["page"])
        contents.append(doc["content"])
        embeddings.append(doc["embedding"])

    collection.insert([pages, contents, embeddings])
    collection.load()


# =========================
# 7️⃣ Search
# =========================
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


# =========================
# 🚀 MAIN
# =========================
if __name__ == "__main__":

    print("Extracting PDF...")
    pages = extract_pdf_text("docs\FAQ Dexa Medica.pdf")

    documents = []

    for page_num, text in pages:
        chunks = chunk_text(text)
        for chunk in chunks:
            embedding = embed_text(chunk)
            documents.append({
                "page": page_num,
                "content": chunk,
                "embedding": embedding
            })

    print("Creating collection...")
    dim = len(documents[0]["embedding"])
    collection = create_collection(dim)

    print("Inserting into Milvus...")
    insert_documents(collection, documents)

    print("Semantic Search Ready 🚀")

    while True:
        query = input("\nSearch query (or 'exit'): ")
        if query.lower() == "exit":
            break

        results = search(collection, query)

        print("\nTop Results:\n")
        for hit in results:
            print(f"Page: {hit.entity.get('page')}")
            print(hit.entity.get("content")[:500])
            print("-" * 50)

