import argparse
import json
from typing import Any, Dict, List, Optional

import numpy as np
from psycopg2.extras import RealDictCursor

try:
    # When executed as a module: python -m back.semantic.search
    from .db_utils import ensure_embedding_column, get_pg_connection, load_model
except Exception:
    # When executed as a script: python back/semantic/search.py
    from db_utils import ensure_embedding_column, get_pg_connection, load_model


def fetch_all_embeddings(conn) -> List[Dict[str, Any]]:
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute(
            "SELECT id, name, url, overview, manufacturer, company_id, name_embedding FROM products WHERE name_embedding IS NOT NULL"
        )
        return list(cur.fetchall())


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def semantic_search(
    query: str,
    top_k: int = 10,
    database_url: Optional[str] = None,
    model_name: Optional[str] = None,
) -> List[Dict[str, Any]]:
    conn = get_pg_connection(database_url)
    try:
        ensure_embedding_column(conn)
        model = load_model(model_name)

        query_vec = model.encode([query], normalize_embeddings=True)[0]
        products = fetch_all_embeddings(conn)
        if not products:
            return []

        prod_matrix: List[np.ndarray] = []
        for p in products:
            emb = p["name_embedding"]
            vec = np.array(emb if isinstance(emb, list) else json.loads(emb))
            prod_matrix.append(vec)

        q = np.array(query_vec)
        sims = [cosine_similarity(q, v) for v in prod_matrix]
        ranked = sorted(zip(products, sims), key=lambda x: x[1], reverse=True)[: max(1, top_k)]

        results: List[Dict[str, Any]] = []
        for item, score in ranked:
            results.append(
                {
                    "id": item["id"],
                    "name": item["name"],
                    "url": item.get("url"),
                    "overview": item.get("overview"),
                    "manufacturer": item.get("manufacturer"),
                    "company_id": item.get("company_id"),
                    "score": score,
                }
            )
        return results
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description="Semantic search over product names")
    parser.add_argument("--database-url", default=None, help="Postgres connection URL (defaults to env DATABASE_URL)")
    parser.add_argument("--model", default=None, help="SentenceTransformers model name (defaults to env SEMANTIC_EMBEDDING_MODEL)")
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()

    results = semantic_search(
        query=args.query,
        top_k=args.top_k,
        database_url=args.database_url,
        model_name=args.model,
    )
    for r in results:
        print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()


