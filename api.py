import os
import json
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional

# LangChain Imports
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# --- Pydantic Schema for Input ---
class QueryRequest(BaseModel):
    """Defines the structure of the JSON request body for the /query endpoint."""
    question: str

# --- A. Configuration and Initialization ---

# 0. API Key Setup
# WARNING: Replace with your actual key or use a secure environment variable setup.
os.environ['GEMINI_API_KEY'] = 'AIzaSyA-R5j7lM4EKF3sqQ4h1H9Ixroh6lvgTfQ' 
print("GEMINI_API_KEY environment variable set.")

# 1. API Key Check
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY environment variable not set.")

# 2. RAG Component Setup
DB_DIRECTORY = "./local_prototype_db"
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

retriever = None
try:
    print(f"Loading vector store from: {DB_DIRECTORY}")
    vectorstore = Chroma(
        persist_directory=DB_DIRECTORY,
        embedding_function=embeddings
    )
    retriever = vectorstore.as_retriever(k=3)
    print("Vector store loaded successfully.")
except Exception as e:
    print(f"FATAL ERROR: Error loading database: {e}")

# 3. LLM Setup
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)

# 4. RAG Prompt Template and Chain Definition
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

if retriever:
    retrieval_chain = (
        {"context": retriever | format_docs, "input": RunnablePassthrough()}
        | ChatPromptTemplate.from_template(
            (
                "You are a helpful and respectful medical information assistant. Always start your response with a strong medical disclaimer.\n"
                "If the CONTEXT provides a direct, specific answer: Use it to answer the question, but keep the disclaimer.\n"
                "If the CONTEXT does NOT provide a specific answer: Provide general, safe, publicly available information (e.g., common causes, when to see a doctor), but strictly do not attempt to diagnose or give specific treatment advice. You may use common knowledge for safety information only.\n\n"
                "CONTEXT: {context}\n\n"
                "QUESTION: {input}"
            )
        )
        | llm
        | StrOutputParser()
    )
else:
    # Define a fallback chain if the database failed to load
    def mock_chain(input_):
        return "Disclaimer: The RAG system could not initialize due to a database loading error. Cannot process query."
    retrieval_chain = mock_chain

# --- B. FastAPI Application ---

app = FastAPI(
    title="Medical RAG Chatbot API",
    description="Backend service for retrieving medical information using Gemini 2.5 Flash and a local vector store.",
    version="1.0.0"
)

# Endpoint 1: Status Check (GET /)
@app.get("/", summary="Check API and Database Status")
def get_status():
    """Returns the operational status of the API and whether the RAG database is ready."""
    return {
        "status": "Medical Chatbot API is running", 
        "db_ready": retriever is not None
    }

# Endpoint 2: Query Submission (POST /query)
@app.post("/query", summary="Submit a medical query and get a RAG-generated response")
def handle_query(request_data: QueryRequest):
    """
    Processes the user's question through the RAG chain (Retrieval + Generation).
    """
    user_input = request_data.question

    try:
        # Check if RAG chain is functional (database loaded)
        if not retriever:
            raise HTTPException(
                status_code=503, 
                detail=retrieval_chain(user_input) # Use the mock chain's error message
            )
            
        # Invoke the RAG chain
        response_text = retrieval_chain.invoke(user_input)
        
        return {
            "answer": response_text,
            "success": True
        }

    except HTTPException:
        # Re-raise explicit HTTP exceptions
        raise
    except Exception as e:
        # Catch all other internal errors (e.g., LLM connection failure)
        print(f"RAG Chain Error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"An internal error occurred during the RAG process: {e}"
        )