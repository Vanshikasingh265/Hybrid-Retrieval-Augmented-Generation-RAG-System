import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_ollama import OllamaLLM

from langchain_core.prompts import PromptTemplate

# ====================================================
# LOAD DATA
# ====================================================

df = pd.read_csv("data/cleaned_complaints.csv")

documents = df["narrative"].tolist()

# ====================================================
# TF-IDF SETUP
# ====================================================

vectorizer = TfidfVectorizer()

tfidf_matrix = vectorizer.fit_transform(documents)

# ====================================================
# FAISS SETUP
# ====================================================

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = FAISS.load_local(
    "vectorstore/db_faiss",
    embedding_model,
    allow_dangerous_deserialization=True
)

# ====================================================
# LOAD LLM
# ====================================================

llm = OllamaLLM(model="llama3")

# ====================================================
# USER QUERY
# ====================================================

query = input("Enter your query: ")

# ====================================================
# TF-IDF SEARCH
# ====================================================

query_vector = vectorizer.transform([query])

tfidf_scores = cosine_similarity(
    query_vector,
    tfidf_matrix
).flatten()

tfidf_top_indices = tfidf_scores.argsort()[-5:][::-1]

# ====================================================
# FAISS SEARCH
# ====================================================

faiss_results = vectorstore.similarity_search(
    query,
    k=5
)

# ====================================================
# MERGE CONTEXT
# ====================================================

context = ""

# Add TF-IDF results
for idx in tfidf_top_indices:

    context += documents[idx] + "\n\n"

# Add FAISS results
for doc in faiss_results:

    context += doc.page_content + "\n\n"

# ====================================================
# PROMPT TEMPLATE
# ====================================================

prompt = PromptTemplate(
    input_variables=["context", "query"],
    template="""
You are an AI complaint analysis system.

Analyze the complaints carefully.

Context:
{context}

User Query:
{query}

Return ONLY valid JSON in this format:

{{
    "category": "...",
    "priority": "...",
    "sentiment": "...",
    "summary": "..."
}}
"""
)

# ====================================================
# FINAL PROMPT
# ====================================================

final_prompt = prompt.format(
    context=context,
    query=query
)

# ====================================================
# GENERATE RESPONSE
# ====================================================

response = llm.invoke(final_prompt)

# ====================================================
# SHOW RESULT
# ====================================================

print("\nAI ANALYSIS:\n")

print(response)