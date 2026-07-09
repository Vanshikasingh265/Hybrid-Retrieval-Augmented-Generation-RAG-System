import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------
# Load cleaned dataset
# ----------------------------

df = pd.read_csv("data/cleaned_complaints.csv")

# ----------------------------
# Get complaint texts
# ----------------------------

documents = df["narrative"].tolist()

# ----------------------------
# Initialize TF-IDF Vectorizer
# ----------------------------

vectorizer = TfidfVectorizer()

# ----------------------------
# Create TF-IDF matrix
# ----------------------------

tfidf_matrix = vectorizer.fit_transform(documents)

# ----------------------------
# User query
# ----------------------------

query = input("Enter your query: ")

# ----------------------------
# Convert query into TF-IDF vector
# ----------------------------

query_vector = vectorizer.transform([query])

# ----------------------------
# Calculate similarity scores
# ----------------------------

similarities = cosine_similarity(
    query_vector,
    tfidf_matrix
).flatten()

# ----------------------------
# Get top 5 results
# ----------------------------

top_indices = similarities.argsort()[-5:][::-1]

# ----------------------------
# Show results
# ----------------------------

print("\nTop Relevant Complaints:\n")

for i, idx in enumerate(top_indices):

    print(f"\nResult {i+1}:\n")

    print(documents[idx])

    print("\n" + "="*80)