import os
import pandas as pd

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Create folders if they don't exist
os.makedirs("data", exist_ok=True)
os.makedirs("vectorstore", exist_ok=True)

# Load dataset
df = pd.read_csv("complaints.csv")

# Keep required columns
df = df[['narrative', 'Product', 'Issue', 'Company']]

# Remove null values
df = df.dropna(subset=['narrative'])

# Remove duplicate narratives
df = df.drop_duplicates(subset=['narrative'])

# Keep only meaningful text
df = df[df['narrative'].str.len() > 40]

# Take sample data
df = df.sample(10000, random_state=42)

# Reset index
df = df.reset_index(drop=True)

# Save cleaned dataset
df.to_csv("data/cleaned_complaints.csv", index=False)

print("Dataset Shape:", df.shape)

# Text splitting
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

all_chunks = []

for text in df['narrative']:
    chunks = text_splitter.split_text(text)
    all_chunks.extend(chunks)

print("Total Chunks:", len(all_chunks))
print("\nFirst Chunk:\n")
print(all_chunks[0])

# Load embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Generate sample embedding
sample_embedding = embedding_model.embed_query(all_chunks[0])

print("\nEmbedding Dimension:", len(sample_embedding))

# Create FAISS vector store
vector_store = FAISS.from_texts(
    all_chunks,
    embedding_model
)

# Save vector database
vector_store.save_local("vectorstore/db_faiss")

print("\nFAISS vector store saved successfully.")


