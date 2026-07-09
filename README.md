# HybridRAG Complaint Intelligence System

An AI-powered Hybrid RAG (Retrieval-Augmented Generation) system built using LangChain, FAISS, TF-IDF, Ollama, and Streamlit for intelligent customer complaint analysis.

---

# Overview

This project combines:

- Semantic Search using FAISS + Embeddings
- Keyword Search using TF-IDF
- Hybrid Retrieval Pipeline
- LLM-based Complaint Analysis
- Structured JSON Outputs

The system retrieves relevant customer complaints using both semantic understanding and keyword matching, then uses an LLM to generate intelligent complaint analysis.

---

# Features

- Hybrid Retrieval (Semantic + Keyword Search)
- FAISS Vector Database
- TF-IDF Keyword Retrieval
- Ollama LLM Integration
- Structured JSON Outputs
- Complaint Classification
- Sentiment Analysis
- Streamlit Frontend
- Local LLM Execution

---

# Tech Stack

| Component | Technology |
|---|---|
| Framework | LangChain |
| LLM | Ollama (Llama3) |
| Vector Database | FAISS |
| Embeddings | Sentence Transformers |
| Keyword Retrieval | TF-IDF |
| Frontend | Streamlit |
| Language | Python |
| Dataset | CFPB Consumer Complaint Dataset |

---

# Project Architecture

```text
                    USER QUERY
                          ↓
               Hybrid Retrieval Engine
               ┌────────────────────┐
               ↓                    ↓
        Semantic Search        Keyword Search
             (FAISS)              (TF-IDF)
               ↓                    ↓
               └──── Merge Results ─┘
                          ↓
                     LLM Analysis
                       (Ollama)
                          ↓
                Structured JSON Output
```


---


## Windows

```bash
venv\Scripts\activate
```

---

# Example Queries

- UPI payment failed
- Credit card fraud
- Loan repayment issue
- Refund delayed
- Money deducted but transaction failed

---

# How It Works

## 1. Data Cleaning

- Removes null values
- Removes duplicates
- Filters low-quality complaints

---

## 2. Chunking

Large complaint narratives are split into smaller chunks using LangChain text splitters.

---

## 3. Embeddings

Text chunks are converted into vector embeddings using Sentence Transformers.

---

## 4. Semantic Retrieval

FAISS retrieves semantically similar complaint chunks.

---

## 5. Keyword Retrieval

TF-IDF retrieves complaints using exact keyword matching.

---

## 6. Hybrid Retrieval

Semantic and keyword retrieval scores are merged for improved accuracy.

---

## 7. LLM Analysis

Ollama analyzes retrieved complaints and generates:

- Complaint category
- Priority
- Sentiment
- Summary

---

# Example Output

```json
{
    "category": "Payment Issue",
    "priority": "High",
    "sentiment": "Negative",
    "summary": "Customers report duplicate deductions and delayed refunds after UPI transactions."
}
```

---

# Future Improvements

- Chat Memory
- Reranking
- FastAPI Backend
- Docker Deployment
- Analytics Dashboard
- Multi-query Retrieval
- LangSmith Monitoring
- User Authentication

---

# Skills Demonstrated

- Retrieval-Augmented Generation (RAG)
- Hybrid Search Systems
- Vector Databases
- Embedding Models
- NLP Pipelines
- LLM Integration
- Prompt Engineering
- AI System Design
- Streamlit Deployment

---

