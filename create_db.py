import pandas as pd

# Load the two files
df_train = pd.read_csv('train_data_chatbot.csv')
df_validate = pd.read_csv('validation_data_chatbot.csv')

# Merge them into a single DataFrame
df_combined = pd.concat([df_train, df_validate], ignore_index=True)

print(f"Total entries loaded: {len(df_combined)}")
# The columns are likely 'Question' and 'Answer'
Q_COL = 'short_question'  
A_COL = 'short_answer'

from langchain_core.documents import Document

langchain_documents = []
source_tag = "Kaggle-General-Health-QA"

for index, row in df_combined.iterrows():
    # Ensure no NaN/missing values cause errors
    question = str(row[Q_COL])
    answer = str(row[A_COL])
    
    # Combine Q&A into the main content for better embedding
    full_text = f"User Question: {question}\nExpert Response: {answer}"
    
    doc = Document(
        page_content=full_text,
        metadata={"source": source_tag, "index_type": "merged_train_validate"}
    )
    langchain_documents.append(doc)

print(f"Converted {len(langchain_documents)} entries to Documents.")

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# Initialize the Encoder (Embedding Model)
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Define the local folder name for your database
db_directory = "./local_prototype_db"

print(f"Starting indexing into ChromaDB at {db_directory}...")

# This function runs the entire vectorization and storage process
vectorstore = Chroma.from_documents(
    documents=langchain_documents,
    embedding=embeddings,
    persist_directory=db_directory
)

# Chroma saves automatically when the process finishes
print(f"🎉 Database created, indexed, and saved locally in {db_directory}")