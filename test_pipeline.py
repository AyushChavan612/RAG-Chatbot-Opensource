import requests
import os

from dotenv import load_dotenv
load_dotenv()

# Qdrant Database (EC2)
QDRANT_URL = os.environ.get("QDRANT_URL", "")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY", "")
COLLECTION_NAME = os.environ.get("KB_VECTOR_TABLE", "virtuebyte_docs")

# Your Custom Hugging Face Space
TEI_URL = os.environ.get("TEI_URL", "")
HF_TOKEN = os.environ.get("HF_TOKEN", "")

# 1. Embed three real chunks
texts = [
    "Qdrant is an open source vector database written in Rust.",
    "AWS EC2 provides resizable compute capacity in the cloud.",
    "FastAPI is a modern Python web framework for building APIs.",
]
vectors = requests.post("TEI_URL", json={"texts": texts}).json()["embeddings"]

# 2. Insert into Qdrant
points = [{"id": i + 1, "vector": vectors[i], "payload": {"text": texts[i]}} for i in range(len(texts))]
r = requests.put(
    f"{"QDRANT_URL"}/collections/virtuebyte_docs/points?wait=true",
    headers={"api-key": "QDRANT_API_KEY"},
    json={"points": points},
)
print("Insert:", r.json())

# 3. Embed a question, search for the closest chunk
query_vec = requests.post("TEI_URL", json={"texts": ["What database technology is used for vectors?"]}).json()["embeddings"][0]
search = requests.post(
    f"{"QDRANT_URL"}/collections/virtuebyte_docs/points/search",
    headers={"api-key": "QDRANT_API_KEY"},
    json={"vector": query_vec, "limit": 2, "with_payload": True},
)
print("Search results:", search.json())


