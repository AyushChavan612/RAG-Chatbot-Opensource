import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Tuple
import boto3
from llama_index.core import SimpleDirectoryReader, Document
from ingestion.loader import build_file_extractor_map

from dotenv import load_dotenv
load_dotenv()

# 1. Environment Detection
from ingestion.config import BASE_TEMP
S3_BUCKET_NAME = os.environ.get("S3_BUCKET_NAME")

# 2. Dynamic Pathing (Lambda containers can ONLY write to /tmp)
DATA_DIR = BASE_TEMP / "raw_files"
MANIFEST_PATH = BASE_TEMP / "manifest.json"
DOCSTORE_PATH = BASE_TEMP / "documents.json"

SUPPORTED_EXTENSIONS = {
    ".pdf", ".docx", ".doc", ".xlsx", ".xls", ".csv", ".pptx", ".ppt",
    ".txt", ".md", ".rtf", ".json", ".yaml", ".yml", ".xml", ".html", ".htm",
}

def sync_from_s3() -> None:
    """Downloads all documents from S3 to local storage before processing."""
    if not S3_BUCKET_NAME:
        print("ℹ️ No S3 bucket specified. Operating purely on local directory.")
        return

    print(f"📥 AWS Environment/S3 Triggered. Syncing from bucket: {S3_BUCKET_NAME}...")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    s3_client = boto3.client("s3")
    
    try:
        paginator = s3_client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=S3_BUCKET_NAME):
            if "Contents" not in page:
                continue
            for obj in page["Contents"]:
                key = obj["Key"]
                if key.endswith("/"):  # Skip directory markers
                    continue
                
                # Replicate S3 prefix structures safely on disk
                local_file_path = DATA_DIR / key
                local_file_path.parent.mkdir(parents=True, exist_ok=True)
                
                print(f"Downloading: {key} -> {local_file_path}")
                s3_client.download_file(S3_BUCKET_NAME, key, str(local_file_path))
    except Exception as e:
        print(f"❌ Critical error sync'ing down S3 bucket data: {str(e)}")
        raise e

def load_manifest() -> Dict[str, str]:
    if not MANIFEST_PATH.exists():
        return {}
    with open(MANIFEST_PATH, "r") as f:
        return json.load(f)

def save_manifest(manifest: Dict[str, str]) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)

def hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()

def scan_data_dir() -> Dict[str, str]:
    current = {}
    if not DATA_DIR.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        
    for path in DATA_DIR.rglob("*"):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            current[str(path)] = hash_file(path)
    return current

def diff_against_manifest(current: Dict[str, str], previous: Dict[str, str]) -> Tuple[List[str], List[str], List[str], List[str]]:
    new_files, changed_files, unchanged_files = [], [], []
    for path, current_hash in current.items():
        if path not in previous:
            new_files.append(path)
        elif previous[path] != current_hash:
            changed_files.append(path)
        else:
            unchanged_files.append(path)
    deleted_files = [path for path in previous if path not in current]
    return new_files, changed_files, unchanged_files, deleted_files

def load_documents(file_paths: List[str]) -> List[Document]:
    if not file_paths:
        return []
    reader = SimpleDirectoryReader(
        input_files=file_paths,
        file_extractor=build_file_extractor_map(),
        filename_as_id=True,
        raise_on_error=False,
    )
    return reader.load_data(show_progress=True)

def update_docstore(new_documents: List[Document], deleted_paths: List[str]) -> None:
    existing = {}
    if DOCSTORE_PATH.exists():
        with open(DOCSTORE_PATH, "r") as f:
            existing = json.load(f)

    for path in deleted_paths:
        existing.pop(path, None)

    for doc in new_documents:
        existing[doc.doc_id] = {
            "text": doc.text,
            "metadata": doc.metadata,
        }

    DOCSTORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(DOCSTORE_PATH, "w") as f:
        json.dump(existing, f, indent=2)

def run() -> dict:
    # Trigger cloud download phase prior to manifest evaluation
    sync_from_s3()

    previous_manifest = load_manifest()
    current_manifest = scan_data_dir()

    new_files, changed_files, unchanged_files, deleted_files = diff_against_manifest(
        current_manifest, previous_manifest
    )

    print(f"New:        {len(new_files)}")
    print(f"Changed:    {len(changed_files)}")
    print(f"Unchanged:  {len(unchanged_files)} (skipped)")
    print(f"Deleted:    {len(deleted_files)}")

    files_to_load = new_files + changed_files
    documents = load_documents(files_to_load)

    update_docstore(documents, deleted_files)
    save_manifest(current_manifest)

    return {"documents_loaded": len(documents)}

if __name__ == "__main__":
    run()