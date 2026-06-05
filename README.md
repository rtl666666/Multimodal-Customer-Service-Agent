# Multimodal Customer Service Agent

This project is a multimodal customer-service RAG API. It uses product manuals and images as the knowledge base, Qdrant local storage for vector search, and DashScope Qwen for text/image reasoning.

## What Is Not Committed

The repository intentionally excludes files that are local, secret, or generated:

- `.env`: local API keys. Create it from `.env.example`.
- `*.log`: runtime logs.
- `__pycache__/`, `*.pyc`: Python cache files.
- `.venv/`, `venv/`, `env/`: local virtual environments.
- `temp_uploads/`: uploaded request images saved during API calls.
- `data/qdrant_storage/`: generated local Qdrant vector database.

The source package `vector_store/` is committed and required by the application.

## Setup For Collaborators

1. Clone the repository:

```bash
git clone https://github.com/rtl666666/Multimodal-Customer-Service-Agent.git
cd Multimodal-Customer-Service-Agent
```

2. Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Create local environment variables:

```bash
copy .env.example .env
```

Then edit `.env` and set your own DashScope API key:

```env
DASHSCOPE_API_KEY=your_real_key_here
```

5. Build or rebuild generated data if needed:

```bash
python scripts/run_preprocessing.py
python scripts/build_vector_db.py
```

The first command prepares `data/processed/` from `data/raw/`. The second command creates `data/qdrant_storage/`, which is ignored by Git because it is a generated local vector database.

6. Start the API:

```bash
python main.py
```

The service listens on:

```text
http://localhost:8000
```

## Basic API Test

Send a text-only request:

```bash
curl -X POST http://localhost:8000/chat ^
  -H "Content-Type: application/json" ^
  -d "{\"question\":\"How do I use this product?\",\"images\":[],\"stream\":false}"
```

For image questions, send base64 image strings in the `images` array.

## Notes

- A collaborator needs their own `.env`; API keys should never be committed.
- If `data/qdrant_storage/` is missing, run `python scripts/build_vector_db.py`.
- If `data/processed/` is missing or stale, run `python scripts/run_preprocessing.py` first.
