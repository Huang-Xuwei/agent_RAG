from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import uuid
from collections import Counter
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv


REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from document_loader import DocumentLoader  # noqa: E402
from embedding import EmbeddingService  # noqa: E402
from milvus_client import MilvusManager  # noqa: E402
from milvus_writer import MilvusWriter  # noqa: E402
from parent_chunk_store import ParentChunkStore  # noqa: E402


AUTO_MERGE_THRESHOLD = int(os.getenv("AUTO_MERGE_THRESHOLD", "2"))
LEAF_RETRIEVE_LEVEL = int(os.getenv("LEAF_RETRIEVE_LEVEL", "3"))


def normalize_text(text: str) -> str:
    text = re.sub(r"^根据第[^，。:：]{1,20}[，,:：]\s*", "", (text or "").strip())
    text = re.sub(r"\s+", "", text)
    return text


def multiset_overlap_ratio(candidate: str, reference: str) -> float:
    ref = normalize_text(reference)
    cand = normalize_text(candidate)
    if not ref or not cand:
        return 0.0
    ref_counter = Counter(ref)
    cand_counter = Counter(cand)
    overlap = sum((ref_counter & cand_counter).values())
    return overlap / max(1, len(ref))


def first_hit_rank(scores: list[float], threshold: float) -> int | None:
    for idx, score in enumerate(scores, 1):
        if score >= threshold:
            return idx
    return None


def read_dataset(dataset_csv: Path) -> list[dict]:
    with dataset_csv.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def make_manager(collection_name: str) -> MilvusManager:
    manager = MilvusManager()
    manager.collection_name = collection_name
    manager.client = None
    return manager


def safe_drop_collection(manager: MilvusManager) -> None:
    try:
        manager.drop_collection()
    except Exception:
        pass


def build_indices(doc_path: Path, filename: str) -> tuple[dict, ParentChunkStore]:
    loader = DocumentLoader()
    docs = loader.load_document(str(doc_path), filename)
    parent_docs = [doc for doc in docs if int(doc.get("chunk_level", 0) or 0) in (1, 2)]
    leaf_docs = [doc for doc in docs if int(doc.get("chunk_level", 0) or 0) == 3]

    parent_store = ParentChunkStore()
    parent_store.upsert_documents(parent_docs)

    suffix = uuid.uuid4().hex[:8]
    full_collection = f"tmp_full_{suffix}"
    leaf_collection = f"tmp_leaf_{suffix}"

    full_manager = make_manager(full_collection)
    leaf_manager = make_manager(leaf_collection)
    safe_drop_collection(full_manager)
    safe_drop_collection(leaf_manager)

    full_embedder = EmbeddingService()
    leaf_embedder = EmbeddingService()
    full_writer = MilvusWriter(embedding_service=full_embedder, milvus_manager=full_manager)
    leaf_writer = MilvusWriter(embedding_service=leaf_embedder, milvus_manager=leaf_manager)

    full_writer.write_documents(docs)
    leaf_writer.write_documents(leaf_docs)

    return (
        {
            "docs": docs,
            "parent_docs": parent_docs,
            "leaf_docs": leaf_docs,
            "full": {"manager": full_manager, "embedder": full_embedder, "collection": full_collection},
            "leaf": {"manager": leaf_manager, "embedder": leaf_embedder, "collection": leaf_collection},
        },
        parent_store,
    )


def merge_to_parent_level(docs: list[dict], parent_store: ParentChunkStore, threshold: int = AUTO_MERGE_THRESHOLD) -> tuple[list[dict], int]:
    groups: dict[str, list[dict]] = {}
    for doc in docs:
        parent_id = (doc.get("parent_chunk_id") or "").strip()
        if parent_id:
            groups.setdefault(parent_id, []).append(doc)

    merge_parent_ids = [parent_id for parent_id, children in groups.items() if len(children) >= threshold]
    if not merge_parent_ids:
        return docs, 0

    parent_docs = parent_store.get_documents_by_ids(merge_parent_ids)
    parent_map = {item.get("chunk_id", ""): item for item in parent_docs if item.get("chunk_id")}

    merged_docs: list[dict] = []
    merged_count = 0
    for doc in docs:
        parent_id = (doc.get("parent_chunk_id") or "").strip()
        if not parent_id or parent_id not in parent_map:
            merged_docs.append(doc)
            continue

        parent_doc = dict(parent_map[parent_id])
        score = doc.get("score")
        if score is not None:
            parent_doc["score"] = max(float(parent_doc.get("score", score)), float(score))
        parent_doc["merged_from_children"] = True
        parent_doc["merged_child_count"] = len(groups[parent_id])
        merged_docs.append(parent_doc)
        merged_count += 1

    deduped: list[dict] = []
    seen = set()
    for item in merged_docs:
        key = item.get("chunk_id") or (item.get("filename"), item.get("page_number"), item.get("text"))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)

    return deduped, merged_count


def auto_merge_documents(docs: list[dict], parent_store: ParentChunkStore, top_k: int) -> tuple[list[dict], dict]:
    merged_docs, merged_count_l3_l2 = merge_to_parent_level(docs, parent_store, AUTO_MERGE_THRESHOLD)
    merged_docs, merged_count_l2_l1 = merge_to_parent_level(merged_docs, parent_store, AUTO_MERGE_THRESHOLD)
    merged_docs.sort(key=lambda item: item.get("score", 0.0), reverse=True)
    merged_docs = merged_docs[:top_k]
    replaced_count = merged_count_l3_l2 + merged_count_l2_l1
    return merged_docs, {
        "auto_merge_applied": replaced_count > 0,
        "auto_merge_replaced_chunks": replaced_count,
        "auto_merge_steps": int(merged_count_l3_l2 > 0) + int(merged_count_l2_l1 > 0),
    }


def retrieve_full(query: str, manager: MilvusManager, embedder: EmbeddingService, top_k: int) -> list[dict]:
    dense_embedding = embedder.get_embeddings([query])[0]
    sparse_embedding = embedder.get_sparse_embedding(query)
    return manager.hybrid_retrieve(
        dense_embedding=dense_embedding,
        sparse_embedding=sparse_embedding,
        top_k=top_k,
        filter_expr="",
    )


def retrieve_leaf_auto_merge(
    query: str,
    manager: MilvusManager,
    embedder: EmbeddingService,
    parent_store: ParentChunkStore,
    top_k: int,
) -> tuple[list[dict], dict]:
    candidate_k = max(top_k * 3, top_k)
    dense_embedding = embedder.get_embeddings([query])[0]
    sparse_embedding = embedder.get_sparse_embedding(query)
    docs = manager.hybrid_retrieve(
        dense_embedding=dense_embedding,
        sparse_embedding=sparse_embedding,
        top_k=candidate_k,
        filter_expr=f"chunk_level == {LEAF_RETRIEVE_LEVEL}",
    )
    merged_docs, merge_meta = auto_merge_documents(docs, parent_store, top_k)
    merge_meta["candidate_k"] = candidate_k
    return merged_docs, merge_meta


def evaluate_strategy(dataset: list[dict], retrieve_fn, context_thresholds: tuple[float, ...]) -> tuple[list[dict], dict]:
    results: list[dict] = []
    context_support_scores: list[float] = []
    top1_support_scores: list[float] = []
    reciprocal_ranks: list[float] = []
    hit_counts = {threshold: 0 for threshold in context_thresholds}

    for row in dataset:
        question = row["question"]
        expected_answer = row["expected_answer"]
        retrieved_docs, extra = retrieve_fn(question)
        chunk_scores = [multiset_overlap_ratio(doc.get("text", ""), expected_answer) for doc in retrieved_docs]
        context_text = "\n".join(doc.get("text", "") for doc in retrieved_docs)
        context_score = multiset_overlap_ratio(context_text, expected_answer)
        top1_score = chunk_scores[0] if chunk_scores else 0.0
        hit_rank = first_hit_rank(chunk_scores, 0.6)
        rr = 1.0 / hit_rank if hit_rank else 0.0

        for threshold in context_thresholds:
            if context_score >= threshold:
                hit_counts[threshold] += 1

        context_support_scores.append(context_score)
        top1_support_scores.append(top1_score)
        reciprocal_ranks.append(rr)
        results.append(
            {
                "question": question,
                "expected_answer": expected_answer,
                "context_support_score": context_score,
                "top1_support_score": top1_score,
                "first_hit_rank_at_0_6": hit_rank,
                "reciprocal_rank_at_0_6": rr,
                "retrieved_count": len(retrieved_docs),
                "retrieved_chunks": [
                    {
                        "chunk_id": doc.get("chunk_id", ""),
                        "chunk_level": doc.get("chunk_level"),
                        "score": doc.get("score"),
                        "support_score": score,
                    }
                    for doc, score in zip(retrieved_docs, chunk_scores)
                ],
                "extra": extra,
            }
        )

    total = max(1, len(dataset))
    summary = {
        "questions": len(dataset),
        "mean_context_support_score": mean(context_support_scores) if context_support_scores else 0.0,
        "mean_top1_support_score": mean(top1_support_scores) if top1_support_scores else 0.0,
        "mrr_at_0_6": mean(reciprocal_ranks) if reciprocal_ranks else 0.0,
    }
    for threshold, count in hit_counts.items():
        summary[f"context_hit_rate_at_{str(threshold).replace('.', '_')}"] = count / total
    return results, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare retrieval quality between full vectorization and leaf-only + auto-merging.")
    parser.add_argument(
        "--doc",
        default="中国刑法.docx",
        help="Document filename under data/documents to evaluate against.",
    )
    parser.add_argument(
        "--dataset",
        default=str(REPO_ROOT / "criminal_law_langsmith_dataset.csv"),
        help="CSV dataset with question and expected_answer columns.",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--keep-collections", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    os.environ.setdefault("MILVUS_TEXT_MAX_LENGTH", "8192")
    os.environ.setdefault("EMBEDDING_MAX_RETRIES", "5")

    doc_path = REPO_ROOT / "data" / "documents" / args.doc
    dataset = read_dataset(Path(args.dataset))
    build_result, parent_store = build_indices(doc_path, args.doc)

    full_manager = build_result["full"]["manager"]
    full_embedder = build_result["full"]["embedder"]
    leaf_manager = build_result["leaf"]["manager"]
    leaf_embedder = build_result["leaf"]["embedder"]

    try:
        full_details, full_summary = evaluate_strategy(
            dataset,
            retrieve_fn=lambda question: (retrieve_full(question, full_manager, full_embedder, args.top_k), {}),
            context_thresholds=(0.6, 0.8),
        )
        leaf_details, leaf_summary = evaluate_strategy(
            dataset,
            retrieve_fn=lambda question: retrieve_leaf_auto_merge(question, leaf_manager, leaf_embedder, parent_store, args.top_k),
            context_thresholds=(0.6, 0.8),
        )
    finally:
        if not args.keep_collections:
            safe_drop_collection(full_manager)
            safe_drop_collection(leaf_manager)

    comparison = {
        "context_hit_rate_at_0_6_delta": leaf_summary["context_hit_rate_at_0_6"] - full_summary["context_hit_rate_at_0_6"],
        "context_hit_rate_at_0_8_delta": leaf_summary["context_hit_rate_at_0_8"] - full_summary["context_hit_rate_at_0_8"],
        "mean_context_support_score_delta": leaf_summary["mean_context_support_score"] - full_summary["mean_context_support_score"],
        "mean_top1_support_score_delta": leaf_summary["mean_top1_support_score"] - full_summary["mean_top1_support_score"],
        "mrr_at_0_6_delta": leaf_summary["mrr_at_0_6"] - full_summary["mrr_at_0_6"],
    }

    payload = {
        "doc": args.doc,
        "dataset_rows": len(dataset),
        "chunk_stats": {
            "all_chunks": len(build_result["docs"]),
            "parent_chunks": len(build_result["parent_docs"]),
            "leaf_chunks": len(build_result["leaf_docs"]),
        },
        "full_vectorization": full_summary,
        "leaf_only_auto_merge": leaf_summary,
        "comparison": comparison,
        "details": {
            "full_vectorization": full_details,
            "leaf_only_auto_merge": leaf_details,
        },
    }

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    print(json.dumps({k: v for k, v in payload.items() if k != "details"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
