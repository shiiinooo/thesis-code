import argparse
import json
from typing import Any, Dict, List, Optional, Tuple

from psycopg2.extras import RealDictCursor

try:
    # When executed as a module: python -m back.semantic.index_embeddings
    from .db_utils import ensure_embedding_column, get_pg_connection, load_model
except Exception:
    # When executed as a script: python back/semantic/index_embeddings.py
    from db_utils import ensure_embedding_column, get_pg_connection, load_model


def fetch_products_missing_embeddings(conn, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    sql = "SELECT id, name FROM products WHERE name IS NOT NULL AND (name_embedding IS NULL OR name_embedding = 'null'::jsonb)"
    params: Tuple[Any, ...] = ()
    if limit is not None and limit > 0:
        sql += " ORDER BY id ASC LIMIT %s"
        params = (limit,)
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute(sql, params)
        return list(cur.fetchall())


def upsert_product_embeddings(conn, embeddings: List[Tuple[int, List[float]]]) -> None:
    with conn.cursor() as cur:
        for product_id, vector in embeddings:
            cur.execute(
                "UPDATE products SET name_embedding = %s::jsonb WHERE id = %s",
                (json.dumps(vector), product_id),
            )
    conn.commit()


def index_product_name_embeddings(
    database_url: Optional[str] = None,
    model_name: Optional[str] = None,
    batch_size: int = 256,
    limit: Optional[int] = None,
) -> int:
    conn = get_pg_connection(database_url)
    try:
        ensure_embedding_column(conn)
        model = load_model(model_name)

        pending = fetch_products_missing_embeddings(conn, limit=limit)
        if not pending:
            return 0

        total_indexed = 0
        for i in range(0, len(pending), batch_size):
            batch = pending[i : i + batch_size]
            names = [row["name"] for row in batch]
            ids = [row["id"] for row in batch]
            vectors = model.encode(names, normalize_embeddings=True).tolist()
            upsert_payload = list(zip(ids, vectors))
            upsert_product_embeddings(conn, upsert_payload)
            total_indexed += len(batch)
        return total_indexed
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description="Index product name embeddings into products.name_embedding (JSONB)")
    parser.add_argument("--database-url", default=None, help="Postgres connection URL (defaults to env DATABASE_URL)")
    parser.add_argument("--model", default=None, help="SentenceTransformers model name (defaults to env SEMANTIC_EMBEDDING_MODEL)")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    count = index_product_name_embeddings(
        database_url=args.database_url,
        model_name=args.model,
        batch_size=args.batch_size,
        limit=args.limit,
    )
    print(f"Indexed {count} product name embeddings")


if __name__ == "__main__":
    main()


