from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from google import generativeai as genai
import os
from dotenv import load_dotenv

load_dotenv()
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "https://bracu-diary-frontend.vercel.app"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

genai.configure(api_key=os.getenv('GEMINI_API_KEY'))
client = chromadb.PersistentClient(path="./chroma_db")
embedding_function = DefaultEmbeddingFunction()
collection = client.get_or_create_collection(name="rag_collection", embedding_function=embedding_function)

def load_documents(file_path="documents.txt"):
    if collection.count() > 0:
        print("Documents already loaded in Chroma.")
        return
    try:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"{file_path} not found.")
        with open(file_path, 'r', encoding='utf-8') as file:
            documents = [line.strip() for line in file if line.strip()]
        if not documents:
            raise ValueError("No documents found in file.")
        ids = [f"doc{i+1}" for i in range(len(documents))]
        collection.add(documents=documents, ids=ids)
        print(f"Loaded {len(documents)} documents into Chroma.")
    except Exception as e:
        print(f"Error loading documents: {str(e)}")
        raise

# Only load documents if chroma_db/ is empty or missing
if not os.path.exists("./chroma_db") or collection.count() == 0:
    load_documents()

class QueryRequest(BaseModel):
    question: str
    top_k: int = 5

@app.post("/ask")
async def ask(request: QueryRequest):
    try:
        results = collection.query(query_texts=[request.question], n_results=request.top_k)
        relevant_docs = results['documents'][0]
        context = "\n".join(relevant_docs)
        prompt = f"Context: {context}\n\nQuestion: {request.question}\n\nAnswer strictly based on the context Do not make anything up by yourself."
        model = genai.GenerativeModel('gemini-2.0-flash')
        response = model.generate_content(prompt)
        return {"answer": response.text, "sources": relevant_docs}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))