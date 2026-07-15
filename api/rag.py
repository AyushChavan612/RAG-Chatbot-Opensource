import os
import requests
from typing import List, Any
from functools import lru_cache
from dotenv import load_dotenv
import qdrant_client

from llama_index.core import VectorStoreIndex, PromptTemplate
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.core.embeddings import BaseEmbedding

load_dotenv()

# Config
QDRANT_URL = os.environ.get("QDRANT_URL", "")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY", "")
COLLECTION_NAME = os.environ.get("KB_VECTOR_TABLE", "virtuebyte_docs")
TEI_URL = os.environ.get("TEI_URL", "")
HF_TOKEN = os.environ.get("HF_TOKEN", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

# ---------------------------------------------------------------------------
# The Custom LlamaIndex Embedding Wrapper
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
        response = requests.post(self.url, json={"texts": texts}, headers=headers)
        if response.status_code != 200:
            raise Exception(f"Embedding failed: {response.text}")
        return response.json()["embeddings"]

    async def _aget_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        return self._get_text_embeddings(texts)

# ---------------------------------------------------------------------------
# The Engineering-Grade RAG Prompt
# ---------------------------------------------------------------------------
VIRTUEBYTE_QA_PROMPT_TMPL = (
    "You are the authoritative internal AI assistant for VirtueByte's engineering team.\n"
    "Your objective is to provide precise, highly technical answers based EXCLUSIVELY on the retrieved context below.\n\n"
    "Context Information:\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n\n"
    "CRITICAL RULES:\n"
    "1. NO HALLUCINATION: If the answer cannot be confidently derived from the context above, you must reply exactly with: 'I cannot find the answer in the provided company documentation.' Do not invent information.\n"
    "2. FORMATTING: Use clean, structured Markdown. Heavily utilize bullet points, bold text, and code blocks to maximize readability for software engineers.\n"
    "3. TONE: Be direct, concise, and professional. Eliminate conversational fluff.\n"
    "4. SYNTHESIS: If multiple context chunks provide fragmented parts of the answer, synthesize them into a single, logical flow.\n\n"
    "Question: {query_str}\n"
    "Answer: "
)
QA_TEMPLATE = PromptTemplate(VIRTUEBYTE_QA_PROMPT_TMPL)

# ---------------------------------------------------------------------------
# Engine Initialization
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_query_engine():
    print("Initializing Hybrid Query Engine (TEI + Qdrant + Gemini)...")
    
    embed_model = CustomSpaceEmbedding(url=TEI_URL, token=HF_TOKEN)
    llm = GoogleGenAI(model="gemini-2.5-flash", api_key=GEMINI_API_KEY)
    
    client = qdrant_client.QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    vector_store = QdrantVectorStore(client=client, collection_name=COLLECTION_NAME)
    
    index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        embed_model=embed_model,
    )
    
    # Inject the custom engineering prompt into the engine
    return index.as_query_engine(
        llm=llm, 
        similarity_top_k=5,
        text_qa_template=QA_TEMPLATE
    )

def ask_question_sync(question: str) -> dict:
    query_engine = get_query_engine()
    response = query_engine.query(question)
    
    return {
        "answer": str(response)
    }