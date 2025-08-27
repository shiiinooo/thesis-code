# This file is deprecated. Please use lib/db_utils.py instead.
# Keeping this for backward compatibility but redirecting to the centralized version.

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', 'lib'))

from db_utils import (
    get_pg_connection,
    ensure_embedding_column,
    load_model,
    DEFAULT_DATABASE_URL,
    DEFAULT_MODEL_NAME
)

# Re-export for backward compatibility
__all__ = ['get_pg_connection', 'ensure_embedding_column', 'load_model', 'DEFAULT_DATABASE_URL', 'DEFAULT_MODEL_NAME']


