import json
import os
from pathlib import Path
from typing import List
from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode

from dotenv import load_dotenv
load_dotenv()

from ingestion.config import BASE_TEMP

FILE_DOCSTORE_PATH = Path(os.environ.get("KB_DOCSTORE_PATH", f"{BASE_TEMP}/documents.json"))
WEB_DOCSTORE_PATH = Path(os.environ.get("KB_WEB_DOCSTORE_PATH", f"{BASE_TEMP}/web_documents.json"))
NODES_OUTPUT_PATH = Path(os.environ.get("KB_NODES_PATH", f"{BASE_TEMP}/nodes.json"))

CHUNK_SIZE = int(os.environ.get("KB_CHUNK_SIZE", 512))      
CHUNK_OVERLAP = int(os.environ.get("KB_CHUNK_OVERLAP", 50))  

HEAVY_METADATA_KEYS = {
    "text_sections", "tables", "charts", "structure", "runs",
    "extraction_errors", "extraction_warnings", "notes", "images",
}

def load_documents_from_docstore(path: Path) -> List[Document]:
    if not path.exists(): return []
    with open(path, "r") as f:
        raw = json.load(f)
    return [Document(text=entry["text"], doc_id=doc_id, metadata=entry.get("metadata", {})) for doc_id, entry in raw.items()]

def sanitize_document_metadata(doc: Document) -> Document:
    metadata = doc.metadata
    extra_text_parts = []
    
    for table in metadata.get("tables", []):
        rows = table.get("data", [])
        if rows:
            extra_text_parts.append("\n".join(" | ".join(str(c) for c in row) for row in rows))

    for chart in metadata.get("charts", []):
        title = chart.get("title", "")
        series_info = chart.get("series_info", [])
        if title or series_info:
            extra_text_parts.append(f"[Chart: {title}] {json.dumps(series_info)}")

    if extra_text_parts:
        new_text = doc.text.rstrip() + "\n\n" + "\n\n".join(extra_text_parts)
        doc.set_content(new_text)

    for key in HEAVY_METADATA_KEYS:
        doc.metadata.pop(key, None)
    return doc

def run() -> dict:
    file_docs = load_documents_from_docstore(FILE_DOCSTORE_PATH)
    web_docs = load_documents_from_docstore(WEB_DOCSTORE_PATH)
    documents = file_docs + web_docs

    if not documents:
        print("No documents found.")
        return {"nodes_out": 0}

    documents = [sanitize_document_metadata(doc) for doc in documents]
    splitter = SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    nodes = splitter.get_nodes_from_documents(documents, show_progress=True)

    serializable = []
    for node in nodes:
        serializable.append({
            "node_id": node.node_id,
            "text": node.text,
            "metadata": node.metadata,
            "source_doc_id": node.source_node.node_id if node.source_node else None,
        })

    NODES_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(NODES_OUTPUT_PATH, "w") as f:
        json.dump(serializable, f, indent=2)

    print(f"Saved {len(nodes)} chunks to {NODES_OUTPUT_PATH}")
    return {"nodes_out": len(nodes)}

if __name__ == "__main__":
    run()