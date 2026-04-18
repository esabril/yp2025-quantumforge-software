from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

try:
    import posthog
except ImportError:
    posthog = None

if posthog is not None:
    posthog.disabled = True

    def _noop_capture(*args, **kwargs):
        return None

    posthog.capture = _noop_capture

import chromadb
from chromadb.config import Settings
from langchain_text_splitters import RecursiveCharacterTextSplitter

os.environ.setdefault("CHROMA_TELEMETRY", "off")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")


EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_COLLECTION_NAME = "knowledge_base"
DEFAULT_KNOWLEDGE_BASE_DIR = Path("data/knowledge_base")
DEFAULT_CHROMA_DIR = Path("chroma_db")


@dataclass(frozen=True)
class IndexConfig:
    knowledge_base_dir: Path = DEFAULT_KNOWLEDGE_BASE_DIR
    persist_directory: Path = DEFAULT_CHROMA_DIR
    collection_name: str = DEFAULT_COLLECTION_NAME
    embedding_model_name: str = EMBEDDING_MODEL_NAME
    chunk_size_words: int = 220
    chunk_overlap_words: int = 40
    verbose: bool = False


def parse_document(file_path: Path) -> Tuple[Dict[str, str], str]:
    text = file_path.read_text(encoding="utf-8").strip()
    lines = text.splitlines()

    source_url = ""
    title = file_path.stem.replace("_", " ")
    body_start = 0

    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("# Source:"):
            source_url = stripped.split(":", maxsplit=1)[1].strip()
            body_start = index + 1
        elif stripped.startswith("# Title:"):
            title = stripped.split(":", maxsplit=1)[1].strip()
            body_start = index + 1
        elif not stripped:
            body_start = index + 1
            break

    body = "\n".join(lines[body_start:]).strip()
    return {"source_url": source_url, "title": title}, body


def build_splitter(chunk_size_words: int, chunk_overlap_words: int) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size_words,
        chunk_overlap=chunk_overlap_words,
        length_function=lambda text: len(text.split()),
        add_start_index=True,
        separators=["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""],
    )


def get_embedding_model(model_name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device="cpu")


def iter_source_files(knowledge_base_dir: Path) -> Iterable[Path]:
    return sorted(knowledge_base_dir.glob("*.txt"))


def build_chunk_records(config: IndexConfig) -> List[Dict[str, object]]:
    splitter = build_splitter(
        chunk_size_words=config.chunk_size_words,
        chunk_overlap_words=config.chunk_overlap_words,
    )

    records: List[Dict[str, object]] = []
    for file_path in iter_source_files(config.knowledge_base_dir):
        base_metadata, body = parse_document(file_path)
        if not body:
            continue

        split_docs = splitter.create_documents(
            texts=[body],
            metadatas=[
                {
                    "file_name": file_path.name,
                    "file_path": str(file_path.resolve()),
                    "document_id": file_path.stem,
                    **base_metadata,
                }
            ],
        )

        total_chunks = len(split_docs)
        for chunk_index, chunk in enumerate(split_docs, start=1):
            start_index = max(0, int(chunk.metadata.get("start_index", 0)))
            records.append(
                {
                    "id": f"{file_path.stem}:{chunk_index:04d}",
                    "text": chunk.page_content,
                    "metadata": {
                        **chunk.metadata,
                        "chunk_id": f"{file_path.stem}:{chunk_index:04d}",
                        "chunk_index": chunk_index,
                        "chunk_count": total_chunks,
                        "start_index": start_index,
                        "end_index": start_index + len(chunk.page_content),
                        "word_count": len(chunk.page_content.split()),
                    },
                }
            )

    return records


def get_collection(config: IndexConfig):
    client = chromadb.PersistentClient(
        path=str(config.persist_directory),
        settings=Settings(anonymized_telemetry=False),
    )
    return client.get_or_create_collection(name=config.collection_name)


def normalize_text(text: str) -> str:
    return text.lower().replace("_", " ").strip()


def lexical_title_search(config: IndexConfig, query: str, limit: int) -> List[Dict[str, object]]:
    collection = get_collection(config)
    results = collection.get(include=["documents", "metadatas"])

    query_normalized = normalize_text(query)
    query_tokens = [token for token in query_normalized.split() if len(token) > 2]
    matches: List[Dict[str, object]] = []

    for chunk_id, document, metadata in zip(
        results.get("ids", []),
        results.get("documents", []),
        results.get("metadatas", []),
    ):
        title = normalize_text(str(metadata.get("title", "")))
        document_id = normalize_text(str(metadata.get("document_id", "")))
        file_name = normalize_text(str(metadata.get("file_name", "")))

        score = 0.0
        if query_normalized == title or query_normalized == document_id:
            score += 100.0
        if title and title in query_normalized:
            score += 25.0
        if document_id and document_id in query_normalized:
            score += 20.0
        if file_name and file_name in query_normalized:
            score += 10.0

        for token in query_tokens:
            if token in title:
                score += 8.0
            if token in document_id:
                score += 5.0

        if score <= 0:
            continue

        matches.append(
            {
                "id": chunk_id,
                "score": -score,
                "content": document,
                "metadata": metadata,
                "retrieval_mode": "lexical",
            }
        )

    matches.sort(key=lambda item: item["score"])
    return matches[:limit]


def create_or_replace_index(config: IndexConfig, recreate: bool = True) -> dict:
    if recreate and config.persist_directory.exists():
        for child in config.persist_directory.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()

    config.persist_directory.mkdir(parents=True, exist_ok=True)
    records = build_chunk_records(config)
    if not records:
        raise ValueError(f"No documents found in {config.knowledge_base_dir.resolve()}")

    collection = get_collection(config)
    if config.verbose:
        print(f"Loading embedding model: {config.embedding_model_name}", flush=True)
    embedding_model = get_embedding_model(config.embedding_model_name)
    embeddings = embedding_model.encode(
        [record["text"] for record in records],
        normalize_embeddings=True,
        show_progress_bar=True,
    ).tolist()

    collection.add(
        ids=[record["id"] for record in records],
        documents=[record["text"] for record in records],
        metadatas=[record["metadata"] for record in records],
        embeddings=embeddings,
    )

    return {
        "documents_indexed": len({record["metadata"]["document_id"] for record in records}),
        "chunks_indexed": len(records),
        "collection_name": config.collection_name,
        "persist_directory": str(config.persist_directory.resolve()),
        "embedding_model": config.embedding_model_name,
    }


def search_index(config: IndexConfig, query: str, limit: int = 5) -> List[Dict[str, object]]:
    if not config.persist_directory.exists():
        raise FileNotFoundError(
            f"Chroma index directory does not exist: {config.persist_directory.resolve()}"
        )

    normalized_query = str(query)

    lexical_results = lexical_title_search(config=config, query=normalized_query, limit=limit)
    lexical_ids = {item["id"] for item in lexical_results}

    collection = get_collection(config)
    if config.verbose:
        print(f"Loading embedding model: {config.embedding_model_name}", flush=True)
    embedding_model = get_embedding_model(config.embedding_model_name)
    try:
        query_embedding = embedding_model.encode(
            [normalized_query],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0].tolist()
    except TypeError:
        # Some dependency combinations are picky about singleton query inputs.
        query_embedding = embedding_model.encode(
            normalized_query,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=limit,
    )

    payload = []
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]
    ids = results.get("ids", [[]])[0]

    for chunk_id, document, metadata, distance in zip(ids, documents, metadatas, distances):
        if chunk_id in lexical_ids:
            continue
        payload.append(
            {
                "id": chunk_id,
                "score": float(distance),
                "content": document,
                "metadata": metadata,
                "retrieval_mode": "semantic",
            }
        )

    combined = lexical_results + payload
    return combined[:limit]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build and query a Chroma vector index for the local knowledge base."
    )
    parser.add_argument("--knowledge-base-dir", default=str(DEFAULT_KNOWLEDGE_BASE_DIR))
    parser.add_argument("--persist-directory", default=str(DEFAULT_CHROMA_DIR))
    parser.add_argument("--collection-name", default=DEFAULT_COLLECTION_NAME)
    parser.add_argument("--embedding-model", default=EMBEDDING_MODEL_NAME)

    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser("build")
    build_parser.add_argument("--chunk-size-words", type=int, default=220)
    build_parser.add_argument("--chunk-overlap-words", type=int, default=40)
    build_parser.add_argument("--append", action="store_true")

    search_parser = subparsers.add_parser("search")
    search_parser.add_argument("query")
    search_parser.add_argument("--limit", type=int, default=5)
    return parser


def make_config_from_args(args: argparse.Namespace) -> IndexConfig:
    return IndexConfig(
        knowledge_base_dir=Path(args.knowledge_base_dir),
        persist_directory=Path(args.persist_directory),
        collection_name=args.collection_name,
        embedding_model_name=args.embedding_model,
        chunk_size_words=getattr(args, "chunk_size_words", 220),
        chunk_overlap_words=getattr(args, "chunk_overlap_words", 40),
        verbose=getattr(args, "verbose", False),
    )


def main() -> None:
    if sys.version_info < (3, 10):
        raise RuntimeError("This vector indexing pipeline requires Python 3.10+.")

    parser = build_arg_parser()
    args = parser.parse_args()
    config = make_config_from_args(args)

    if args.command == "build":
        print(json.dumps(create_or_replace_index(config, recreate=not args.append), ensure_ascii=False, indent=2))
        return

    if args.command == "search":
        print(json.dumps(search_index(config, query=args.query, limit=args.limit), ensure_ascii=False, indent=2))
        return

    parser.error(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
