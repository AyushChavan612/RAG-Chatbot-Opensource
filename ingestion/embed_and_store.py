import json
import os
import requests
from pathlib import Path
from typing import List, Any

from dotenv import load_dotenv
load_dotenv()

import qdrant_client
from llama_index.core.schema import TextNode
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.core.embeddings import BaseEmbedding

# ---------------------------------------------------------------------------
# Config 
# ---------------------------------------------------------------------------
from ingestion.config import BASE_TEMP
NODES_PATH = Path(os.environ.get("KB_NODES_PATH", f"{BASE_TEMP}/nodes.json"))

# Qdrant Database (EC2)
QDRANT_URL = os.environ.get("QDRANT_URL", "")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY", "")
COLLECTION_NAME = os.environ.get("KB_VECTOR_TABLE", "virtuebyte_docs")

# Your Custom Hugging Face Space
TEI_URL = os.environ.get("TEI_URL", "")
HF_TOKEN = os.environ.get("HF_TOKEN", "")

# ---------------------------------------------------------------------------
# The Custom LlamaIndex Wrapper (Matches your test script exactly)
# ---------------------------------------------------------------------------
class CustomSpaceEmbedding(BaseEmbedding):
    url: str
    token: str

    def __init__(self, url: str, token: str, **kwargs: Any):
        super().__init__(url=url, token=token, **kwargs)

    @classmethod
    def class_name(cls) -> str:
        return "CustomSpaceEmbedding"

    def _get_query_embedding(self, query: str) -> List[float]:
        return self._get_text_embeddings([query])[0]

    async def _aget_query_embedding(self, query: str) -> List[float]:
        return self._get_query_embedding(query)

    def _get_text_embedding(self, text: str) -> List[float]:
        return self._get_text_embeddings([text])[0]

    async def _aget_text_embedding(self, text: str) -> List[float]:
        return self._get_text_embedding(text)

    def _get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        
        # Uses your exact {"texts": texts} payload format
        response = requests.post(self.url, json={"texts": texts}, headers=headers)
        
        if response.status_code != 200:
            raise Exception(f"Embedding failed: {response.text}")
            
        # Extracts exactly how your test script did
        return response.json()["embeddings"]

    async def _aget_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        return self._get_text_embeddings(texts)

# ---------------------------------------------------------------------------
# Load chunks
# ---------------------------------------------------------------------------
def load_nodes() -> List[TextNode]:
    if not NODES_PATH.exists():
        raise FileNotFoundError(f"{NODES_PATH} not found. Run chunk_run.py first.")
    with open(NODES_PATH, "r") as f:
        raw = json.load(f)
    nodes = []
    for entry in raw:
        nodes.append(TextNode(
            text=entry["text"],
            id_=entry["node_id"],
            metadata=entry.get("metadata", {}),
        ))
    return nodes

# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def run() -> dict:
    nodes = load_nodes()
    if not nodes:
        print("No chunks to embed. Exiting.")
        return {"embedded": 0}

    print("🔌 Connecting to Custom Hugging Face Endpoint...")
    # Instantiate our new custom class instead of TextEmbeddingsInference
    embed_model = CustomSpaceEmbedding(url=TEI_URL, token=HF_TOKEN)

    print(f"🔌 Connecting to Qdrant Database at {QDRANT_URL}...")
    client = qdrant_client.QdrantClient(
        url=QDRANT_URL,
        api_key=QDRANT_API_KEY if QDRANT_API_KEY else None
    )
    
    vector_store = QdrantVectorStore(client=client, collection_name=COLLECTION_NAME)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    print(f"🚀 Embedding and pushing {len(nodes)} chunks to Qdrant...")
    
    VectorStoreIndex(
        nodes=nodes,
        storage_context=storage_context,
        embed_model=embed_model,
        show_progress=True,
    )

    print("✅ All vectors successfully stored in Qdrant!")
    return {"embedded": len(nodes)}

if __name__ == "__main__":
    run()