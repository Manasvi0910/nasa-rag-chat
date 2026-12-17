import chromadb
from chromadb.config import Settings
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from typing import Dict, List, Optional
from pathlib import Path

EMBEDDING_MODEL = "text-embedding-3-small"
MAX_CONTEXT_CHARS_PER_DOC = 1500


def discover_chroma_backends() -> Dict[str, Dict[str, str]]:
    """Discover available ChromaDB backends in the project directory"""
    backends = {}
    current_dir = Path(".")

    # Any directory whose name looks like a ChromaDB persistence directory
    candidate_dirs = [
        d for d in current_dir.iterdir()
        if d.is_dir() and "chroma" in d.name.lower()
    ]

    for dir_path in candidate_dirs:
        try:
            client = chromadb.PersistentClient(
                path=str(dir_path),
                settings=Settings(anonymized_telemetry=False),
            )
            collections = client.list_collections()

            for collection in collections:
                key = f"{dir_path.name}::{collection.name}"
                try:
                    doc_count = collection.count()
                except Exception:
                    doc_count = "unknown"

                backends[key] = {
                    "directory": str(dir_path),
                    "collection_name": collection.name,
                    "display_name": f"{dir_path.name} / {collection.name} ({doc_count} docs)",
                    "document_count": str(doc_count),
                }
        except Exception as e:
            key = f"{dir_path.name}::error"
            backends[key] = {
                "directory": str(dir_path),
                "collection_name": "",
                "display_name": f"{dir_path.name} (error: {str(e)[:60]})",
                "document_count": "0",
            }

    return backends


def initialize_rag_system(chroma_dir: str, collection_name: str):
    """Initialize the RAG system with specified backend (cached for performance)"""
    try:
        client = chromadb.PersistentClient(
            path=chroma_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        embedding_function = OpenAIEmbeddingFunction(model_name=EMBEDDING_MODEL)
        collection = client.get_collection(
            name=collection_name,
            embedding_function=embedding_function,
        )
        return collection, True, None
    except Exception as e:
        return None, False, str(e)


def retrieve_documents(collection, query: str, n_results: int = 3,
                      mission_filter: Optional[str] = None) -> Optional[Dict]:
    """Retrieve relevant documents from ChromaDB with optional filtering"""

    where_filter = None

    if mission_filter and mission_filter.lower() not in ("all", "all missions", ""):
        where_filter = {"mission": mission_filter}

    results = collection.query(
        query_texts=[query],
        n_results=n_results,
        where=where_filter,
    )

    return results


def format_context(documents: List[str], metadatas: List[Dict]) -> str:
    """Format retrieved documents into context"""
    if not documents:
        return ""

    context_parts = ["Retrieved NASA mission document excerpts:"]

    seen = set()
    source_num = 0
    for document, metadata in zip(documents, metadatas):
        if document in seen:
            continue
        seen.add(document)
        source_num += 1
        i = source_num

        mission = metadata.get("mission", "unknown")
        mission_display = mission.replace("_", " ").title()

        source = metadata.get("source", "unknown source")
        category = metadata.get("document_category", "general_document")
        category_display = category.replace("_", " ").title()

        header = f"[Source {i}: {mission_display} - {source} ({category_display})]"
        context_parts.append(header)

        if len(document) > MAX_CONTEXT_CHARS_PER_DOC:
            document = document[:MAX_CONTEXT_CHARS_PER_DOC] + "..."
        context_parts.append(document)

    return "\n".join(context_parts)