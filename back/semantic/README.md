Semantic Search (Python)
========================

Adds a simple semantic search pipeline over the `products` table using SentenceTransformers.

Files:
- `db_utils.py`: shared DB connection, model loader, and column creation.
- `index_embeddings.py`: creates `products.name_embedding` (if missing) and populates embeddings for product names.
- `search.py`: encodes user query and runs cosine-similarity search against stored vectors.

Install
-------

```bash
pip install -r back/semantic/requirements.txt
```

Optionally set environment variables:
- `DATABASE_URL` (default: `postgres://postgres:postgres@localhost:5432/postgres`)
- `SEMANTIC_EMBEDDING_MODEL` (default: `sentence-transformers/all-MiniLM-L6-v2`)

Index embeddings
----------------

```bash
python back/semantic/index_embeddings.py --batch-size 256 --limit 5000
```

Search
------

```bash
python back/semantic/search.py --query "reaction wheel" --top-k 10
```

Output is JSON per line with `id`, `name`, URLs, and a similarity `score`.

Notes
-----
- Embeddings are stored as JSON arrays in `products.name_embedding`.
- Cosine similarity is computed client-side for simplicity; you can later migrate to pgvector for in-DB similarity.


