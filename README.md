# Thesis Code

This repository contains code for agentic, RAG, and semantic search experiments used in a thesis project.

## Structure
- back/: backend code for agentic (Node/TS), rag (Python), semantic (Python)
- front/: small UI runner
- test/: evaluation scripts and plots

## Setup
- Python: see back/rag/requirements.txt and back/semantic/requirements.txt
- Node: back/agentic/package.json

### Environment variables
Copy `.env.example` to `.env` and fill your values:

```
cp .env.example .env
```

Required:
- `DATABASE_URL` (e.g., `postgresql://user:pass@host:5432/db`)
- `OPENAI_API_KEY` (if using OpenAI models)
