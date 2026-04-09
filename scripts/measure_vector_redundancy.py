from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Iterable

from dotenv import load_dotenv
from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyPDFLoader,
    UnstructuredExcelLoader,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from document_loader import DocumentLoader  # noqa: E402
from embedding import EmbeddingService  # noqa: E402
from milvus_client import MilvusManager  # noqa: E402


def load_raw_texts(file_path: Path) -> list[str]:
    lower = file_path.name.lower()
    if lower.endswith(".pdf"):
        loader = PyPDFLoader(str(file_path))
    elif lower.endswith((".docx", ".doc")):
        loader = Docx2txtLoader(str(file_path))
    elif lower.endswith((".xlsx", ".xls")):
        loader = UnstructuredExcelLoader(str(file_path))
    else:
        return []

    docs = loader.load()
    return [(doc.page_content or "").strip() for doc in docs if (doc.page_content or "").strip()]


def resolve_files(source: str, corpus_dir: Path) -> list[Path]:
    supported = {".pdf", ".docx", ".doc", ".xlsx", ".xls"}
    if source == "folder":
        return sorted([path for path in corpus_dir.iterdir() if path.suffix.lower() in supported])

    manager = MilvusManager()
    manager.init_collection()
    rows = manager.query(output_fields=["filename"], limit=10000)
    indexed_names = sorted({row.get("filename") for row in rows if row.get("filename")})
    return [corpus_dir / name for name in indexed_names if (corpus_dir / name).exists()]


def compute_metrics(files: Iterable[Path], dim: int) -> tuple[list[dict], dict]:
    loader = DocumentLoader()
    embedder = EmbeddingService()
    per_doc: list[dict] = []
    agg = Counter()

    for path in files:
        raw_texts = load_raw_texts(path)
        raw_chars = sum(len(text) for text in raw_texts)

        chunked = loader.load_document(str(path), path.name)
        by_level = {level: [doc for doc in chunked if doc["chunk_level"] == level] for level in (1, 2, 3)}

        all_docs = chunked
        leaf_docs = by_level[3]

        embedder.fit_corpus([doc["text"] for doc in all_docs])
        all_sparse = embedder.get_sparse_embeddings([doc["text"] for doc in all_docs])

        embedder.fit_corpus([doc["text"] for doc in leaf_docs])
        leaf_sparse = embedder.get_sparse_embeddings([doc["text"] for doc in leaf_docs])

        all_vectors = len(all_docs)
        leaf_vectors = len(leaf_docs)
        all_chars = sum(len(doc["text"]) for doc in all_docs)
        leaf_chars = sum(len(doc["text"]) for doc in leaf_docs)
        all_dense_bytes = all_vectors * dim * 4
        leaf_dense_bytes = leaf_vectors * dim * 4
        all_sparse_nnz = sum(len(item) for item in all_sparse)
        leaf_sparse_nnz = sum(len(item) for item in leaf_sparse)

        row = {
            "filename": path.name,
            "raw_chars": raw_chars,
            "l1": len(by_level[1]),
            "l2": len(by_level[2]),
            "l3": len(by_level[3]),
            "all_vectors": all_vectors,
            "leaf_vectors": leaf_vectors,
            "vector_reduction_pct": (all_vectors - leaf_vectors) / all_vectors * 100 if all_vectors else 0.0,
            "all_chars": all_chars,
            "leaf_chars": leaf_chars,
            "embedded_char_reduction_pct": (all_chars - leaf_chars) / all_chars * 100 if all_chars else 0.0,
            "all_vs_raw_multiplier": all_chars / raw_chars if raw_chars else 0.0,
            "leaf_vs_raw_multiplier": leaf_chars / raw_chars if raw_chars else 0.0,
            "all_dense_mb": all_dense_bytes / (1024 * 1024),
            "leaf_dense_mb": leaf_dense_bytes / (1024 * 1024),
            "dense_mb_reduction_pct": (all_dense_bytes - leaf_dense_bytes) / all_dense_bytes * 100 if all_dense_bytes else 0.0,
            "all_sparse_nnz": all_sparse_nnz,
            "leaf_sparse_nnz": leaf_sparse_nnz,
            "sparse_nnz_reduction_pct": (all_sparse_nnz - leaf_sparse_nnz) / all_sparse_nnz * 100 if all_sparse_nnz else 0.0,
        }
        per_doc.append(row)

        agg["raw_chars"] += raw_chars
        agg["l1"] += len(by_level[1])
        agg["l2"] += len(by_level[2])
        agg["l3"] += len(by_level[3])
        agg["all_vectors"] += all_vectors
        agg["leaf_vectors"] += leaf_vectors
        agg["all_chars"] += all_chars
        agg["leaf_chars"] += leaf_chars
        agg["all_dense_bytes"] += all_dense_bytes
        agg["leaf_dense_bytes"] += leaf_dense_bytes
        agg["all_sparse_nnz"] += all_sparse_nnz
        agg["leaf_sparse_nnz"] += leaf_sparse_nnz

    summary = {
        "files": len(per_doc),
        "raw_chars": agg["raw_chars"],
        "l1": agg["l1"],
        "l2": agg["l2"],
        "l3": agg["l3"],
        "all_vectors": agg["all_vectors"],
        "leaf_vectors": agg["leaf_vectors"],
        "vector_reduction_pct": (agg["all_vectors"] - agg["leaf_vectors"]) / agg["all_vectors"] * 100 if agg["all_vectors"] else 0.0,
        "all_chars": agg["all_chars"],
        "leaf_chars": agg["leaf_chars"],
        "embedded_char_reduction_pct": (agg["all_chars"] - agg["leaf_chars"]) / agg["all_chars"] * 100 if agg["all_chars"] else 0.0,
        "all_vs_raw_multiplier": agg["all_chars"] / agg["raw_chars"] if agg["raw_chars"] else 0.0,
        "leaf_vs_raw_multiplier": agg["leaf_chars"] / agg["raw_chars"] if agg["raw_chars"] else 0.0,
        "all_dense_mb": agg["all_dense_bytes"] / (1024 * 1024),
        "leaf_dense_mb": agg["leaf_dense_bytes"] / (1024 * 1024),
        "dense_mb_reduction_pct": (agg["all_dense_bytes"] - agg["leaf_dense_bytes"]) / agg["all_dense_bytes"] * 100 if agg["all_dense_bytes"] else 0.0,
        "all_sparse_nnz": agg["all_sparse_nnz"],
        "leaf_sparse_nnz": agg["leaf_sparse_nnz"],
        "sparse_nnz_reduction_pct": (agg["all_sparse_nnz"] - agg["leaf_sparse_nnz"]) / agg["all_sparse_nnz"] * 100 if agg["all_sparse_nnz"] else 0.0,
    }
    return per_doc, summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure vector redundancy reduction of three-level chunking with leaf-only vectorization."
    )
    parser.add_argument(
        "--source",
        choices=("folder", "indexed"),
        default="folder",
        help="Use all files under data/documents or only files currently indexed in Milvus.",
    )
    parser.add_argument(
        "--corpus-dir",
        default=str(REPO_ROOT / "data" / "documents"),
        help="Directory containing source documents.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print only JSON output.",
    )
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    dim = int(os.getenv("EMBEDDING_DIM", "1024"))
    corpus_dir = Path(args.corpus_dir)
    files = resolve_files(args.source, corpus_dir)
    per_doc, summary = compute_metrics(files, dim)

    payload = {
        "source": args.source,
        "embedding_dim": dim,
        "files": [str(path) for path in files],
        "per_doc": per_doc,
        "summary": summary,
    }

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    print(f"source={args.source}")
    print(f"embedding_dim={dim}")
    print("files=")
    for path in files:
        print(f"  - {path.name}")

    print("\nper_doc=")
    for row in per_doc:
        print(json.dumps(row, ensure_ascii=False))

    print("\nsummary=")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
