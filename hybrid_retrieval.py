import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# ----------------------------
# Load dataset
# ----------------------------

df = pd.read_csv("data/cleaned_complaints.csv")

documents = df["narrative"].tolist()

# ----------------------------
# TF-IDF SETUP
# ----------------------------

vectorizer = TfidfVectorizer()

tfidf_matrix = vectorizer.fit_transform(documents)

# ----------------------------
# FAISS SETUP
# ----------------------------

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = FAISS.load_local(
    "vectorstore/db_faiss",
    embedding_model,
    allow_dangerous_deserialization=True
)

# ----------------------------
# USER QUERY
# ----------------------------

query = input("Enter your query: ")

# ====================================================
# TF-IDF SEARCH
# ====================================================

query_vector = vectorizer.transform([query])

tfidf_scores = cosine_similarity(
    query_vector,
    tfidf_matrix
).flatten()

# ----------------------------
# Get top TF-IDF results
# ----------------------------

tfidf_top_indices = tfidf_scores.argsort()[-10:][::-1]

# ====================================================
# FAISS SEARCH
# ====================================================

faiss_results = vectorstore.similarity_search_with_score(
    query,
    k=10
)

# ====================================================
# COMBINE RESULTS
# ====================================================

hybrid_results = []

# Add TF-IDF results
for idx in tfidf_top_indices:

    hybrid_results.append({
        "text": documents[idx],
        "score": tfidf_scores[idx] * 0.3
    })

# Add FAISS results
for doc, score in faiss_results:

    hybrid_results.append({
        "text": doc.page_content,
        "score": (1 / (1 + score)) * 0.7
    })

# ====================================================
# SORT RESULTS
# ====================================================

hybrid_results = sorted(
    hybrid_results,
    key=lambda x: x["score"],
    reverse=True
)

# ====================================================
# REMOVE DUPLICATES
# ====================================================

seen = set()

final_results = []

for item in hybrid_results:

    if item["text"] not in seen:

        final_results.append(item)

        seen.add(item["text"])

# ====================================================
# SHOW RESULTS
# ====================================================

print("\nTop Hybrid Results:\n")

for i, result in enumerate(final_results[:5]):

    print(f"\nResult {i+1}")

    print(f"\nScore: {result['score']:.4f}")

    print("\nText:\n")

    print(result["text"])

    print("\n" + "="*80)