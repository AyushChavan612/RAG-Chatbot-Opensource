import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Set
from urllib.parse import urljoin, urlparse
import requests
import trafilatura
from llama_index.core import Document

from dotenv import load_dotenv
load_dotenv()

from ingestion.config import BASE_TEMP
BASE_URL = os.environ.get("KB_WEBSITE_URL", "https://virtuebytech.com/")

MANIFEST_PATH = Path(os.environ.get("KB_WEB_MANIFEST_PATH", f"{BASE_TEMP}/web_manifest.json"))
DOCSTORE_PATH = Path(os.environ.get("KB_WEB_DOCSTORE_PATH", f"{BASE_TEMP}/web_documents.json"))

HEADERS = {"User-Agent": "KnowledgeBaseBot/1.0 (+internal company tool)"}
REQUEST_TIMEOUT = 15        
DELAY_BETWEEN_REQUESTS = 1  

def discover_urls_via_sitemap(base_url: str) -> List[str]:
    sitemap_url = urljoin(base_url, "/sitemap.xml")
    try:
        resp = requests.get(sitemap_url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
        if resp.status_code != 200:
            return []
    except requests.RequestException:
        return []

    from xml.etree import ElementTree
    try:
        root = ElementTree.fromstring(resp.content)
    except ElementTree.ParseError:
        return []

    urls = []
    for elem in root.iter():
        if elem.tag.endswith("loc") and elem.text:
            urls.append(elem.text.strip())
    return urls

def discover_urls_by_crawling(base_url: str, max_pages: int = 50) -> List[str]:
    from bs4 import BeautifulSoup
    domain = urlparse(base_url).netloc
    seen: Set[str] = set()
    to_visit = [base_url]
    discovered = []

    while to_visit and len(discovered) < max_pages:
        url = to_visit.pop(0)
        if url in seen: continue
        seen.add(url)

        try:
            resp = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
            time.sleep(DELAY_BETWEEN_REQUESTS)
            if resp.status_code != 200: continue
        except requests.RequestException:
            continue

        discovered.append(url)
        soup = BeautifulSoup(resp.text, "html.parser")
        for link in soup.find_all("a", href=True):
            next_url = urljoin(url, link["href"]).split("#")[0]
            if urlparse(next_url).netloc == domain and next_url not in seen:
                to_visit.append(next_url)
    return discovered

def discover_urls(base_url: str) -> List[str]:
    urls = discover_urls_via_sitemap(base_url)
    if urls: return urls
    return discover_urls_by_crawling(base_url)

def fetch_and_extract(url: str) -> Document | None:
    try:
        resp = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
        if resp.status_code != 200: return None
    except requests.RequestException:
        return None

    text = trafilatura.extract(resp.text, include_tables=True, include_links=False)
    if not text or not text.strip(): return None

    metadata = trafilatura.extract_metadata(resp.text)
    title = metadata.title if metadata and metadata.title else url

    return Document(
        text=text,
        doc_id=url,
        metadata={"source": "website", "url": url, "title": title},
    )

def run() -> dict:
    previous_manifest = {}
    if MANIFEST_PATH.exists():
        with open(MANIFEST_PATH, "r") as f:
            previous_manifest = json.load(f)

    urls = discover_urls(BASE_URL)
    documents, current_manifest = [], {}
    
    for url in urls:
        doc = fetch_and_extract(url)
        time.sleep(DELAY_BETWEEN_REQUESTS)
        if not doc: continue

        content_hash = hashlib.sha256(doc.text.encode("utf-8")).hexdigest()
        current_manifest[url] = content_hash

        if url not in previous_manifest or previous_manifest[url] != content_hash:
            documents.append(doc)

    deleted_urls = [u for u in previous_manifest if u not in current_manifest]

    existing = {}
    if DOCSTORE_PATH.exists():
        with open(DOCSTORE_PATH, "r") as f:
            existing = json.load(f)

    for url in deleted_urls:
        existing.pop(url, None)
    for doc in documents:
        existing[doc.doc_id] = {"text": doc.text, "metadata": doc.metadata}

    DOCSTORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(DOCSTORE_PATH, "w") as f:
        json.dump(existing, f, indent=2)

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_PATH, "w") as f:
        json.dump(current_manifest, f, indent=2)

    return {"documents_loaded": len(documents)}

if __name__ == "__main__":
    run()