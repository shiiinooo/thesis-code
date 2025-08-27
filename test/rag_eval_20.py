#!/usr/bin/env python3
import json
import os
import sys
import time
from typing import List, Dict, Any
from dotenv import load_dotenv

# Ensure project root on path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

load_dotenv()

DATASET_PATH = os.path.join(os.path.dirname(__file__), "test_queries_with_results.json")
OUT_PATH = os.path.join(os.path.dirname(__file__), "rag_eval_20_results.json")


def extract_ids_from_rag_response(response: str) -> List[int]:
    """Extract product IDs from RAG response, preferring structured output and avoiding year-like noise."""
    ids: List[int] = []
    # 0) Look for backend JSON_IDS trailer first
    try:
        import re
        m = re.search(r"JSON_IDS:\s*(\[.*\])\s*$", response, flags=re.DOTALL)
        if m:
            arr = json.loads(m.group(1))
            if isinstance(arr, list):
                ids = [int(x) for x in arr if isinstance(x, int)]
                if ids:
                    return ids[:20]
    except Exception:
        pass
    # 1) Try JSON
    try:
        parsed = json.loads(response)
        if isinstance(parsed, list):
            for item in parsed:
                if isinstance(item, dict) and 'id' in item and isinstance(item['id'], int):
                    ids.append(int(item['id']))
        elif isinstance(parsed, dict):
            for key in ['results', 'products', 'data']:
                arr = parsed.get(key)
                if isinstance(arr, list):
                    for item in arr:
                        if isinstance(item, dict) and 'id' in item and isinstance(item['id'], int):
                            ids.append(int(item['id']))
    except Exception:
        pass

    # 2) Labeled id fallback
    if not ids:
        try:
            import re
            labeled = re.findall(r'(?i)\bid\s*[:=\s]\s*(\d{3,})\b', response)
            seen = set()
            for tok in labeled:
                val = int(tok)
                if 1 <= val <= 10000000 and val not in seen:
                    ids.append(val)
                    seen.add(val)
        except Exception:
            pass

    return ids[:20]


def micro_precision(results: List[List[int]], golds: List[List[int]]) -> float:
    total_correct = 0
    total_returned = 0
    for found_ids, expected_ids in zip(results, golds):
        found = set(found_ids or [])
        gold = set(expected_ids or [])
        total_correct += len(found & gold)
        total_returned += len(found)
    return (total_correct / total_returned) if total_returned > 0 else 0.0


def main() -> None:
    # Lazy import RAG backend
    try:
        from back.rag.backend import init_database, get_response
    except Exception as e:
        print(f"❌ RAG backend not importable: {e}")
        return

    # Dataset
    with open(DATASET_PATH, "r") as f:
        dataset = json.load(f)

    queries = list(dataset.keys())[:20]

    # DB
    db_url = os.environ.get("DATABASE_URL", "")

    try:
        db = init_database(db_url)
    except Exception as e:
        print(f"❌ Failed to init database: {e}")
        return

    found_all: List[List[int]] = []
    gold_all: List[List[int]] = []
    per_query: Dict[str, Dict[str, Any]] = {}

    print("Evaluating RAG on first 20 queries...\n")

    for i, q in enumerate(queries, 1):
        gold_ids = dataset[q]
        try:
            start = time.time()
            response = get_response(q, db, [])
            elapsed = time.time() - start
            found_ids = extract_ids_from_rag_response(response)
        except Exception as e:
            print(f"  {i:02d}. FAIL   | {q[:60]}... | error: {str(e)[:80]}")
            found_ids = []
            elapsed = 0.0

        found_all.append(found_ids)
        gold_all.append(gold_ids)

        overlap = sorted(list(set(found_ids) & set(gold_ids)))
        print(
            f"  {i:02d}. OK     | {q[:60]}... | returned={len(found_ids):2d} | gold={len(gold_ids):2d} | overlap={len(overlap):2d} | {elapsed:.2f}s"
        )
        print(f"       found: {found_ids}")
        print(f"       gold : {gold_ids}")
        print(f"       hit  : {overlap}")

        per_query[q] = {
            "returned": found_ids,
            "gold": gold_ids,
            "overlap": overlap,
            "elapsed_s": round(elapsed, 2),
        }

        time.sleep(0.05)

    prec = micro_precision(found_all, gold_all)
    print("\nMicro-averaged precision (first 20): {:.3f}".format(prec))

    with open(OUT_PATH, "w") as f:
        json.dump({
            "precision": prec,
            "queries": per_query,
        }, f, indent=2)
    print(f"Saved per-query results to {OUT_PATH}")


if __name__ == "__main__":
    main()


