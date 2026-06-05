# Collaboration Guide

This document explains how a collaborator can clone the project, edit it in VS Code, run the full local environment, and submit changes back to GitHub.

## 1. Clone The Project

Open a terminal in the folder where you want to store the project:

```bash
git clone https://github.com/rtl666666/Multimodal-Customer-Service-Agent.git
cd Multimodal-Customer-Service-Agent
code .
```

`code .` opens the project in VS Code.

## 2. Prepare The Python Environment

In the VS Code terminal:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux, activate the environment with:

```bash
source .venv/bin/activate
```

## 3. Configure Local Secrets

Create your own `.env` file:

```bash
copy .env.example .env
```

On macOS or Linux:

```bash
cp .env.example .env
```

Then edit `.env`:

```env
DASHSCOPE_API_KEY=your_real_key_here
```

Do not commit `.env`. Each developer should use their own API key.

## 4. Build Local Runtime Data

If you need the full RAG functionality, build the local processed data and vector database:

```bash
python scripts/run_preprocessing.py
python scripts/build_vector_db.py
```

These commands generate local runtime files such as `data/qdrant_storage/`. That directory is ignored by Git and should not be committed.

## 5. Run The API

Start the service:

```bash
python main.py
```

The API runs at:

```text
http://localhost:8000
```

## 6. Start A New Development Task

Always start from the latest `main` branch:

```bash
git checkout main
git pull
```

Create a new branch for your change:

```bash
git checkout -b feature/your-feature-name
```

Examples:

```bash
git checkout -b feature/improve-readme
git checkout -b fix/image-upload-error
```

## 7. Edit Code In VS Code

Make your changes normally in VS Code.

Before committing, check what changed:

```bash
git status
git diff
```

## 8. Commit Your Changes

Stage and commit:

```bash
git add .
git commit -m "Describe what you changed"
```

Use a clear commit message, for example:

```bash
git commit -m "Fix image upload error handling"
```

## 9. Push Your Branch

Push your branch to GitHub:

```bash
git push -u origin feature/your-feature-name
```

After the first push, later pushes from the same branch can use:

```bash
git push
```

## 10. Create A Pull Request

Open the repository on GitHub:

```text
https://github.com/rtl666666/Multimodal-Customer-Service-Agent
```

GitHub will usually show a **Compare & pull request** button for your branch. Click it, describe your changes, and submit the Pull Request.

The project owner or another collaborator can review and merge it into `main`.

## 11. Continue Working After Review

If reviewers request changes, edit the same branch, then commit and push again:

```bash
git status
git add .
git commit -m "Address review feedback"
git push
```

The Pull Request updates automatically.

## 12. Files You Should Not Commit

The project already ignores common local and generated files:

- `.env`
- `.venv/`, `venv/`, `env/`
- `__pycache__/`
- `*.pyc`
- `*.log`
- `temp_uploads/`
- `data/qdrant_storage/`

If `git status` shows any secret, cache, log, or generated database file, do not commit it.

## 13. Common Commands

Check current branch and status:

```bash
git status
```

See commit history:

```bash
git log --oneline
```

Switch branches:

```bash
git checkout branch-name
```

Update local `main`:

```bash
git checkout main
git pull
```

Create a new feature branch:

```bash
git checkout -b feature/new-task
```

Push current branch:

```bash
git push
```
