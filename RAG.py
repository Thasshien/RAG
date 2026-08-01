# %% [markdown]
# Needed imports

# %%
from lib2to3.fixes.fix_input import context
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader,PyMuPDFLoader,TextLoader
from langchain_community.llms import Ollama
import numpy as np
from sentence_transformers import SentenceTransformer
import chromadb
import uuid
from typing import List,Dict,Any
from pathlib import Path
import requests
URL = "http://localhost:8001"

# %% [markdown]
# Processing pdfs

# %%
def process_texts():
    all_documents = []
    txt_dir = Path("./PDFs") 
    txt_files = list(txt_dir.glob("**/*.txt"))

    print(f"Found {len(txt_files)} TXT files to process")
    
    for txt_file in txt_files:
        print(f"\nProcessing: {txt_file.name}")
        try:
            loader = TextLoader(str(txt_file), encoding="utf-8")
            documents = loader.load()    
            
            # Add source information to metadata
            for doc in documents:
                doc.metadata['source_file'] = txt_file.name
                doc.metadata['file_type'] = 'txt'
            
            all_documents.extend(documents)
            print(f"  ✓ Loaded {len(documents)} documents")
            
        except Exception as e:
            print(f"  ✗ Error: {e}")
    
    print(f"\nTotal documents loaded: {len(all_documents)}")
    return all_documents

# %% [markdown]
# Chunking the documents

# %%
def split_documents(documents,chunk_size = 350,chunk_overlap = 50):
  text_splitter = RecursiveCharacterTextSplitter(
      chunk_size = chunk_size,
      chunk_overlap = chunk_overlap,
      length_function = len,
      separators = ["\n\n", "\n", ".", "!", "?"]
  )
  split_docs = text_splitter.split_documents(documents)

  if split_docs:
    print(f"Split documents into {len(split_docs)} chunks.")
    print(f"Example chunk: ")
    print(f"Content: {split_docs[0].page_content}")
    print(f"Metadata: {split_docs[0].metadata}")
  else:
    print("No documents to split.")

  return split_docs

# %% [markdown]
# Embedding the chunks

# %%
class embeddingManager:
  def __init__(self,model_name : str = "all-MiniLM-L6-v2"):
    #hugging face model for sentence embedding
    self.model_name = model_name
    self.model = None
    self._load_model()

  def _load_model(self):
    try:
      print(f"Loading embedding model: {self.model_name}")
      self.model = SentenceTransformer(self.model_name)
      print(f"Embedding model loaded successfully.Embedding dimension: {self.model.get_sentence_embedding_dimension()}")
    except Exception as e:
      print(f"Error loading embedding model: {e}")

  def generate_embeddings(self,texts:list[str]) -> np.ndarray:#returns numpy array
    if self.model is None:
      self._load_model()
    print(f"Generating embedding for {len(texts)} texts....")
    embeddings = self.model.encode(texts, show_progress_bar = True)
    print("Embedding generated successfully.")
    return embeddings

# %% [markdown]
# Adding the contents in Vector DB

# %%
class VectorStore:
  def __init__(self,collection_name: str = "pdf_documents",persist_directory: str = "./data/vector_store"):
    self.collection_name = collection_name
    self.persist_directory = persist_directory
    self.client = None
    self.collection = None
    self._initialize_vector_store()

  def _initialize_vector_store(self):
    try:
      print("Initializing vector store...")
      self.client = chromadb.PersistentClient(path = self.persist_directory)

      self.collection = self.client.get_or_create_collection(
        name = self.collection_name,
        metadata= {"description": "PDF document embeddings for RAG"}
      )

      print(f"Vector store initialized successfully. Collection name: {self.collection_name}")
      '''if self.collection.count() > 0:
        all_docs = self.collection.get(include=['documents', 'metadatas', 'embeddings'])
        for i, (doc_text, metadata, embedding) in enumerate(zip(
                all_docs['documents'], all_docs['metadatas'], all_docs['embeddings'])):
            print(f"Index: {i}")
            print(f"Text: {doc_text}")  # first 100 chars
            print(f"Metadata: {metadata}")
            print(f"Embedding length: {len(embedding)}")
            print("----------")
      else:
          print("No documents found in the collection.")'''
    except Exception as e:
      print(f"Error initializing vector store: {e}")

  def add_documents(self,documents: List[Dict[str,Any]],embeddings : np.ndarray):
    try:
      if(len(documents) != len(embeddings)):
        raise ValueError("Number of documents and embeddings must be equal.")
      print(f"Adding {len(documents)} documents to the vector store.")
      ids = []
      metadatas = []
      documents_text = []
      embedding_list = []

      for i ,(doc,embedding) in enumerate(zip(documents,embeddings)):
        doc_id = f"doc_{uuid.uuid4().hex[:8]}_{i}"
        ids.append(doc_id)

        metadata = dict(doc.metadata)
        metadata['doc_index'] = i
        metadata['content_length'] = len(doc.page_content)
        metadatas.append(metadata)

        documents_text.append(doc.page_content)
        embedding_list.append(embedding.tolist())

      try:
        print("Adding documents to the vector store...")
        self.collection.add(
          documents = documents_text,
          metadatas = metadatas,
          ids = ids,
          embeddings = embedding_list
        )
        print("Documents added successfully.")
      except Exception as e:
        print(f"Error adding documents to the vector store {e}")

    except Exception as e:
      print(f"Error adding documents to the vector store: {e}")



# %% [markdown]
# Retriever Pipeline

# %%
class RAGRetriver:

  def __init__(self,vector_store: VectorStore,embedding_manager: embeddingManager):
    self.vector_store = vector_store
    self.embedding_manager = embedding_manager

  def retrieve(self, query:str, top_k:int = 5, score_threshold:float = 0.0) -> list[Dict[str,Any]]:
    print(f"Retrieving documents for query: {query}")
    query_embedding = self.embedding_manager.generate_embeddings([query])[0]

    try:
      results = self.vector_store.collection.query(
        query_embeddings = [query_embedding.tolist()],
        n_results = top_k,
      )

      retrieved_docs = []

      if results['documents'] and results['documents'][0]:
        documents = results['documents'][0]
        metadatas = results['metadatas'][0]
        distances = results['distances'][0]
        ids = results['ids'][0]

        for i,(doc_id,document,metadata,distance) in enumerate(zip(ids,documents,metadatas,distances)):
          similarity_score = 1 - distance
          if similarity_score >= score_threshold:
            retrieved_docs.append({
                'id':doc_id,
                'content':document,
                'metadata':metadata,
                'similarity_score':similarity_score,
                'distance':distance,
                'rank':i + 1,
            })
        print("Retrieved docs")
        return retrieved_docs
      else:
        print("No documents found")
        return []
    except Exception as e:
      print(f"Error retrieving documents: {e}")
      return []


# %%
class OllamaLLM:
    def __init__(self, model_name: str = "llama3", temperature: float = 0.1):
        """
        Initialize the Ollama LLM.

        Args:
            model_name (str): Name of the Ollama model, e.g., "llama3".
            temperature (float): Controls randomness in responses.
        """
        self.model_name = model_name
        self.temperature = temperature
        self.llm = Ollama(model=self.model_name, temperature=self.temperature)
        print(f"Initialized Ollama LLM with model: {self.model_name}")

    def generate_response(self, query: str, context: str) -> str:
      """
      Generate a response from Ollama using provided context and query.
      Returns the full response as a string.

      Args:
          query (str): The user's question.
          context (str): Retrieved context from your vector store.

      Returns:
          str: Full generated response.
      """
      if not context.strip():
          return "No relevant response found."

      # Updated prompt with formal/professional tone
      prompt_template = """You are an AI assistant for a school/college chatbot. 
  Using the context below, answer the question **directly and concisely**. 
  Your tone should be **formal and professional**, suitable for students and staff. 
  Avoid jokes, casual phrases, or overly friendly expressions.

  Context:
  {context}

  Question:
  {question}

  Answer:"""

      prompt = prompt_template.format(context=context, question=query)

      try:
          # Call the LLM and get full response
          response = self.llm(prompt)
          text = response.content if hasattr(response, "content") else response
          if text and text.strip():
              return text
          else:
              return "No relevant response found."
      except Exception as e:
          return f"Error generating response: {str(e)}"




# %%
def rag_simple_ollama(query, retriever, llm, top_k=3):
    results = retriever.retrieve(query, top_k=top_k)
    context = "\n\n".join([doc['content'] for doc in results][:top_k]) if results else ""

    if not context.strip():
        # Fallback to API
        reply = requests.post(f"{URL}/query", json={"query": query})
        try:
            data = reply.json()  # full JSON
            return data.get("result", "")  # return only the text, not the nested dict
        except Exception as e:
            return f"Fallback failed: {str(e)}"

    return llm.generate_response(query=query, context=context)