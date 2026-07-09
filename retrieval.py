from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_community.vectorstores import FAISS

# ----------------------------
# Load embedding model
# ----------------------------

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ----------------------------
# Load FAISS database
# ----------------------------

vectorstore = FAISS.load_local(
    "vectorstore/db_faiss",
    embedding_model,
    allow_dangerous_deserialization=True
)

# ----------------------------
# User query
# ----------------------------

query = input("Enter your query: ")

# ----------------------------
# Similarity search
# ----------------------------

results = vectorstore.similarity_search(
    query,
    k=5
)

# ----------------------------
# Show retrieved chunks
# ----------------------------

print("\nTop Relevant Complaints:\n")

for i, doc in enumerate(results):

    print(f"\nResult {i+1}:\n")

    print(doc.page_content)

    print("\n" + "="*80)