import os
from typing import Optional, Dict, Any
import psycopg2
from psycopg2.extras import RealDictCursor

try:
    from sentence_transformers import SentenceTransformer
except ImportError as e:
    raise RuntimeError(
        "sentence-transformers is required. Install with: pip install sentence-transformers"
    ) from e


# Defaults configurable via environment (no hardcoded credentials)
DEFAULT_DATABASE_URL = os.environ.get("DATABASE_URL", "")
DEFAULT_MODEL_NAME = os.environ.get(
    "SEMANTIC_EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)


def get_pg_connection(database_url: Optional[str] = None):
    """Get a PostgreSQL connection using the provided URL or default"""
    return psycopg2.connect(database_url or DEFAULT_DATABASE_URL)


def get_pg_connection_from_params(conn_params: Dict[str, Any]):
    """Get a PostgreSQL connection using connection parameters dictionary"""
    return psycopg2.connect(**conn_params)


def get_pg_connection_with_dict_cursor(database_url: Optional[str] = None):
    """Get a PostgreSQL connection that returns results as dictionaries"""
    return psycopg2.connect(database_url or DEFAULT_DATABASE_URL, cursor_factory=RealDictCursor)


def ensure_embedding_column(conn) -> None:
    """
    Ensure the products table has a JSONB column to store name embeddings.
    Column: products.name_embedding JSONB
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            DO $$
            BEGIN
                IF NOT EXISTS (
                    SELECT 1
                    FROM information_schema.columns
                    WHERE table_name = 'products' AND column_name = 'name_embedding'
                ) THEN
                    ALTER TABLE products ADD COLUMN name_embedding JSONB;
                END IF;
            END
            $$;
            """
        )
    conn.commit()


def load_model(model_name: Optional[str] = None) -> SentenceTransformer:
    """Load the sentence transformer model for embeddings"""
    # Force CPU device to avoid GPU/MPS backends
    return SentenceTransformer(model_name or DEFAULT_MODEL_NAME, device="cpu")


def test_connection(conn_params: Optional[Dict[str, Any]] = None, database_url: Optional[str] = None) -> bool:
    """Test database connection and return True if successful"""
    try:
        if conn_params:
            conn = get_pg_connection_from_params(conn_params)
        else:
            conn = get_pg_connection(database_url)
        
        with conn.cursor() as cur:
            cur.execute("SELECT 1")
            cur.fetchone()
        
        conn.close()
        return True
    except Exception as e:
        print(f"❌ Database connection failed: {e}")
        return False


def get_database_info(conn) -> Dict[str, Any]:
    """Get basic information about the database"""
    info = {}
    
    try:
        with conn.cursor() as cur:
            # Get database name
            cur.execute("SELECT current_database()")
            info['database_name'] = cur.fetchone()[0]
            
            # Get table count
            cur.execute("""
                SELECT COUNT(*) 
                FROM information_schema.tables 
                WHERE table_schema = 'public'
            """)
            info['table_count'] = cur.fetchone()[0]
            
            # Get products count
            cur.execute("SELECT COUNT(*) FROM products")
            info['products_count'] = cur.fetchone()[0]
            
    except Exception as e:
        print(f"❌ Error getting database info: {e}")
        info['error'] = str(e)
    
    return info
