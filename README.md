# Multimodal Customer Service Agent

This project is a multimodal customer-service RAG API. It uses product manuals and images as the knowledge base, Qdrant local storage for vector search, and DashScope Qwen for text/image reasoning.

## What Is Not Committed

The repository intentionally excludes files that are local, secret, or generated:

- `.env`: local API keys. Create it from `.env.example`.
- `*.log`: runtime logs.
- `__pycache__/`, `*.pyc`: Python cache files.
- `.venv/`, `venv/`, `env/`: local virtual environments.
- `temp_uploads/`: uploaded request images saved during API calls.
- `data/qdrant_storage/` and `data/qdrant_storage_v2/`: generated local Qdrant vector databases.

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
API_BEARER_TOKEN=test-token
REQUIRE_BEARER_TOKEN=1
QWEN_TEXT_MODEL=qwen-plus
```

`API_BEARER_TOKEN` is the token expected in `Authorization: Bearer ...`. If it is left empty, the API still requires a Bearer header but accepts any non-empty token.

5. Build or rebuild generated v2 data if needed:

```bash
python scripts/run_preprocessing_v2.py
python scripts/build_vector_db_v2.py --stage text
```

The first command prepares `data/processed_v2/` from `data/raw/`. The second command creates `data/qdrant_storage_v2/`, which is ignored by Git because it is a generated local vector database.

For hidden image-heavy tests, build the image index as well:

```bash
python scripts/build_vector_db_v2.py --stage images
```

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
  -H "Authorization: Bearer test-token" ^
  -d "{\"question\":\"How do I use this product?\",\"images\":[],\"stream\":false}"
```

For image questions, send base64 image strings in the `images` array.

## Notes

- A collaborator needs their own `.env`; API keys should never be committed.
- If `data/qdrant_storage_v2/` is missing, run `python scripts/build_vector_db_v2.py --stage text`.
- If `data/processed_v2/` is missing or stale, run `python scripts/run_preprocessing_v2.py` first.
