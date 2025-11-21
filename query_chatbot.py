import os
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from getpass import getpass 
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# 1. Configuration and Initialization
# ------------------------------------

# --- A. Load API Key Securely ---
try:
    # Attempt to load from environment first (best practice)
    GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
    if not GEMINI_API_KEY:
        print("Please enter your Gemini API Key (it will be hidden as you type/paste):")
        GEMINI_API_KEY = getpass()
        os.environ["GEMINI_API_KEY"] = GEMINI_API_KEY # Set for the session
except Exception as e:
    print(f"Error handling API key: {e}")
    exit()

# --- B. Initialize LLM and Embeddings ---

# The model we use for the chatbot (Gemini 2.5 Flash)
# Requires 'pip install langchain-google-genai'
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)

# The embedding model (MUST be the same as used for database creation)
# Requires 'pip install langchain-huggingface'
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# --- C. Load the Vector Database ---

db_directory = "./local_prototype_db"

print(f"Loading knowledge base from: {db_directory}...")

try:
    # Requires 'pip install langchain-chroma'
    vectorstore = Chroma(
        persist_directory=db_directory,
        embedding_function=embeddings
    )
except Exception as e:
    print(f"\nERROR: Could not load database. Ensure 'local_prototype_db' is complete and in this folder.")
    print(f"Details: {e}")
    exit()
    
retriever = vectorstore.as_retriever(k=3) # Retrieve the top 3 most relevant documents

print("Knowledge base loaded successfully.")

# 2. Define the RAG Prompt Template
# ---------------------------------

# This template instructs the LLM on its role and provides the retrieved context.
prompt = ChatPromptTemplate.from_template(
    (
        "You are a helpful and respectful medical information assistant. "
        "**Always start your response with a strong medical disclaimer.**\n\n"
        "**If the CONTEXT provides a direct, specific answer:** Use it to answer the question, but keep the disclaimer.\n"
        "**If the CONTEXT does NOT provide a specific answer (e.g., for general symptoms like stomach pain):** "
        "Provide general, safe, publicly available information (e.g., common causes, when to see a doctor), "
        "but strictly **do not attempt to diagnose** or give specific treatment advice. You may use common knowledge for safety information only.\n\n"
        "CONTEXT: {context}\n\n"
        "QUESTION: {input}"
)
)
# 3. Create the RAG Chain (NEW, STABLE METHOD)
# ------------------------

def format_docs(docs):
    # Formats the retrieved documents into a single string for the prompt
    return "\n\n".join(doc.page_content for doc in docs)

# This creates a simple, stable RAG chain using the Runnable interface:
# 1. Context: Use the retriever, then format the docs.
# 2. Input: The user's question, passed straight through.
# 3. Combine with the prompt, pass to the LLM, and parse the output.
retrieval_chain = (
    {"context": retriever | format_docs, "input": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)


# 4. Main Chat Loop
# ------------------

print("\n--- Medical Chatbot Prototype Ready ---")
print("Ask a question about the medical knowledge base (type 'quit' to exit).")

while True:
    user_input = input("You: ")
    
    if user_input.lower() in ["quit", "exit"]:
        print("Thank you for using the chatbot. Goodbye!")
        break
        
    if not user_input.strip():
        continue
        
    try:
        # The chain takes the user_input directly
        print("Bot thinking...")
        response_text = retrieval_chain.invoke(user_input)
        
        # The final answer is the direct text output
        print(f"\nBot: {response_text}\n")

    except Exception as e:
        # Catch potential errors like API key failure
        if "API_KEY" in str(e) or "authentication" in str(e):
             print("\nERROR: Check your GEMINI_API_KEY value. It might be incorrect or have expired.")
        else:
            print(f"\nAn unexpected error occurred: {e}")
        break