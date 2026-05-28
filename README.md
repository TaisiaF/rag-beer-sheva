# RAG Beer Sheva — Hybrid Retrieval System

## Overview

This project implements a Hybrid RAG (Retrieval-Augmented Generation) system for searching entertainment venues, restaurants, study places, and services in Beer Sheva and the surrounding area.

The system combines:

* Vector Search using ChromaDB
* BM25 keyword retrieval
* Hybrid Retrieval using Reciprocal Rank Fusion (RRF)
* Cross-Encoder reranking
* Evaluation pipeline with difficult semantic queries

The project was built as part of an academic assignment focused on modern RAG architectures.

---

# Features

## Retrieval Layer

### Vector Search

* Embeddings generated using:

  * `gemini-embedding-001`
* Stored and queried using:

  * `ChromaDB`

### BM25 Search

* Classical lexical retrieval using:

  * `rank-bm25`

### Hybrid Retrieval

* Combines vector and keyword retrieval using:

  * Reciprocal Rank Fusion (RRF)

---

## Reranking Layer

Top retrieved documents are reranked using a Cross-Encoder model:

```python
cross-encoder/ms-marco-MiniLM-L-6-v2
```

This improves semantic relevance and ranking precision.

---

# Project Structure

```text
rag-beer-sheva/
│
├── .env
├── .gitignore
├── README.md
├── requirements.txt
│
├── data/
│   ├── __init__.py
│   └── places_data.py
│
├── src/
│   ├── __init__.py
│   ├── embeddings.py
│   ├── load_data.py
│   ├── vector_store.py
│   ├── bm25_search.py
│   ├── hybrid_search.py
│   ├── reranker.py
│   ├── evaluator.py
│   └── main.py
```

---

# Installation

## 1. Clone the repository

```bash
git clone <your-repository-url>
cd rag-beer-sheva
```

---

## 2. Create virtual environment

### Windows

```bash
py -m venv venv
venv\Scripts\activate
```

### Linux / Mac

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## 3. Install dependencies

```bash
py -m pip install -r requirements.txt
```

---

# Environment Variables

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_api_key_here
HF_HUB_DISABLE_SYMLINKS_WARNING=1
```

---

# Running the Project

## Start the application

```bash
py src/main.py
```

---

# Evaluation

The project includes predefined difficult semantic queries such as:

* Quiet place to study with good coffee and no loud music
* Relaxed bar suitable for a date
* Vegan restaurant suitable for laptop work

The evaluation compares:

* Vector Retrieval only
* Hybrid Retrieval + Reranking

---

# Technologies Used

* Python
* ChromaDB
* Gemini Embeddings API
* HuggingFace Sentence Transformers
* BM25
* Cross-Encoder Models

---

# Retrieval Architecture

## Hybrid Retrieval Formula

RRF scoring:

RRF(d) = Σ 1 / (k + rank(d))

Where:

* `rank(d)` = ranking position
* `k` = smoothing constant

---

# Future Improvements

Possible future enhancements:

* Streamlit Web UI
* Conversational RAG
* Geo-location filtering
* Metadata filtering
* Better multilingual embedding models
* Real-time business APIs
* Evaluation metrics (MRR, Recall@K, Precision@K)

---

# Author

Developed as part of a Retrieval-Augmented Generation academic project.
