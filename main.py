from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

from RAG import embeddingManager, VectorStore, RAGRetriver, OllamaLLM, rag_simple_ollama

embedding_manager = embeddingManager()
vector_store = VectorStore()
retriever = RAGRetriver(vector_store, embedding_manager)
llm = OllamaLLM()


class QueryRequest(BaseModel):
	query: str


app = FastAPI()

app.add_middleware(
	CORSMiddleware,
	allow_origins=["*"],
	allow_credentials=True,
	allow_methods=["*"],
	allow_headers=["*"],
)


@app.post("/query")
async def query(request: QueryRequest):
	results = rag_simple_ollama(request.query, retriever, llm)
	return {"result": results}


if __name__ == "__main__":
	uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
