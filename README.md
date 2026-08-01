# RAG Project

A retrieval-augmented generation demo built with FastAPI, ChromaDB, Sentence Transformers, and Ollama.

## What it does

- Loads source documents from `PDFs/`
- Splits them into chunks
- Generates embeddings with `sentence-transformers`
- Stores vectors in a local ChromaDB persistence directory
- Retrieves relevant context and uses an Ollama model to answer queries
- Exposes a FastAPI endpoint for chat/query requests

## Project Structure

- `main.py` - FastAPI app that exposes the `/query` endpoint
- `RAG.py` - document processing, vector store, retrieval, and generation logic
- `RAG.ipynb` - notebook version of the pipeline and experiments
- `PDFs/` - source documents to index
- `data/vector_store/` - local ChromaDB persistence directory, generated on your machine
- `requirements.txt` - Python dependencies

## Prerequisites

- Python 3.10+ recommended
- Ollama installed and running locally
- A model available in Ollama, such as `llama3`

## Setup

1. Create and activate a virtual environment.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

2. Install dependencies.

```powershell
pip install -r requirements.txt
```

3. Make sure Ollama is running and the model is available.

```powershell
ollama pull llama3
ollama serve
```

## Running the API

Start the FastAPI app with:

```powershell
python main.py
```

The server runs on `http://0.0.0.0:8000` by default.

You can also start it with Uvicorn:

```powershell
uvicorn main:app --reload
```

### Query endpoint

- `POST /query`
- Body:

```json
{
  "query": "What is this project about?"
}
```

Example request:

```powershell
curl -X POST http://127.0.0.1:8000/query -H "Content-Type: application/json" -d "{\"query\":\"What is this project about?\"}"
```

## Building the Vector Store

The ChromaDB store lives in `data/vector_store/` and is generated locally.

To populate it:

- Put your source text files in `PDFs/`
- Run the document loading, splitting, embedding, and insert steps from `RAG.py` or the notebook `RAG.ipynb`

If you delete `data/vector_store/`, it will be recreated the next time you rebuild the embeddings locally.

## Notes

- `data/` and `venv/` are ignored by git on purpose
- No `.env` file is required in the current setup
- The repo is designed so generated vector data stays local and is not pushed to GitHub

## Example Workflow

1. Add documents to `PDFs/`
2. Run the indexing code from `RAG.py` or `RAG.ipynb`
3. Start the API with `python main.py`
4. Send queries to `/query`

## Troubleshooting

- If embeddings are not loading, check that `sentence-transformers` can download the model
- If Ollama requests fail, confirm `ollama serve` is running and the chosen model exists
- If you want a fresh index, clear `data/vector_store/` and rebuild the embeddings
