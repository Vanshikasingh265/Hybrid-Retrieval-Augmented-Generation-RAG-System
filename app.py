import streamlit as st
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_ollama import OllamaLLM

from langchain_core.prompts import PromptTemplate

# ====================================================
# PAGE TITLE
# ====================================================

st.title("HybridRAG Complaint Intelligence System")

st.write("AI-powered complaint analysis using Hybrid Retrieval + LLMs")

# ====================================================
# LOAD DATA
# ====================================================

@st.cache_resource
def load_data():

    df = pd.read_csv("data/cleaned_complaints.csv")

    return df

df = load_data()

documents = df["narrative"].tolist()

# ====================================================
# TF-IDF SETUP
# ====================================================

@st.cache_resource
def setup_tfidf():

    vectorizer = TfidfVectorizer()

    tfidf_matrix = vectorizer.fit_transform(documents)

    return vectorizer, tfidf_matrix

vectorizer, tfidf_matrix = setup_tfidf()

# ====================================================
# FAISS SETUP
# ====================================================

@st.cache_resource
def load_vectorstore():

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.load_local(
        "vectorstore/db_faiss",
        embedding_model,
        allow_dangerous_deserialization=True
    )

    return vectorstore

vectorstore = load_vectorstore()

# ====================================================
# LOAD LLM
# ====================================================

llm = OllamaLLM(model="llama3")

# ====================================================
# USER INPUT
# ====================================================

query = st.text_input("Enter Complaint Query")

# ====================================================
# ANALYZE BUTTON
# ====================================================

if st.button("Analyze Complaint"):

    # --------------------------------------------
    # TF-IDF Retrieval
    # --------------------------------------------

    query_vector = vectorizer.transform([query])

    tfidf_scores = cosine_similarity(
        query_vector,
        tfidf_matrix
    ).flatten()

    tfidf_top_indices = tfidf_scores.argsort()[-5:][::-1]

    # --------------------------------------------
    # FAISS Retrieval
    # --------------------------------------------

    faiss_results = vectorstore.similarity_search(
        query,
        k=5
    )

    # --------------------------------------------
    # Merge Context
    # --------------------------------------------

    context = ""

    retrieved_chunks = []

    # TF-IDF Results
    for idx in tfidf_top_indices:

        text = documents[idx]

        retrieved_chunks.append(text)

        context += text + "\n\n"

    # FAISS Results
    for doc in faiss_results:

        retrieved_chunks.append(doc.page_content)

        context += doc.page_content + "\n\n"

    # --------------------------------------------
    # Prompt
    # --------------------------------------------

    prompt = PromptTemplate(
        input_variables=["context", "query"],
        template="""
You are an AI complaint analysis system.

Analyze the complaints carefully.

Context:
{context}

User Query:
{query}

Return ONLY valid JSON:

{{
    "category": "...",
    "priority": "...",
    "sentiment": "...",
    "summary": "..."
}}
"""
    )

    final_prompt = prompt.format(
        context=context,
        query=query
    )

    # --------------------------------------------
    # LLM Response
    # --------------------------------------------

    response = llm.invoke(final_prompt)

    # --------------------------------------------
    # Show AI Analysis
    # --------------------------------------------

    st.subheader("AI Analysis")

    st.code(response, language="json")

    # --------------------------------------------
    # Show Retrieved Complaints
    # --------------------------------------------

    st.subheader("Retrieved Complaints")

    for i, chunk in enumerate(retrieved_chunks[:5]):

        st.write(f"### Complaint {i+1}")

        st.write(chunk)

        st.divider()