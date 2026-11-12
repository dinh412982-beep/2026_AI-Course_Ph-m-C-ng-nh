# 🚦 Vietnamese Traffic Law Semantic Search Engine

A hybrid semantic information retrieval system designed to query Vietnamese traffic regulations (Decree 100/2019/ND-CP & Decree 123/2021/ND-CP) using natural language queries.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Flask](https://img.shields.io/badge/Backend-Flask%20REST%20API-lightgrey.svg)
![PostgreSQL](https://img.shields.io/badge/Database-PostgreSQL%2016%20%2B%20pgvector-336791.svg)
![Docker](https://img.shields.io/badge/Deployment-Docker%20Compose-2496ED.svg)

---

## 📌 Overview

Traditional keyword-based legal search engines often fail when users describe traffic violations using colloquial language rather than exact legal terminology. Conversely, pure dense vector search (SBERT) can suffer from semantic drift when short queries contain high-value domain keywords.

This project implements a **Two-Stage Hybrid Retrieval Pipeline** combining **Vietnamese-SBERT** embeddings with a **Keyword Boosting Reranker**, achieving **87.5% Recall@1** and **100% Recall@2** on domain evaluation benchmarks.

---

## 🏗️ System Architecture

                                text
                            [User Query]
                                │
                                ▼
                [Flask REST API + Smalltalk Filter] ──► (Fast-path response for greetings)
                                │
                                ▼
                [Underthesea Word Segmentation] ───────► ("mũ bảo hiểm" → "mũ_bảo_hiểm")
                                │
                                ▼
                [Vietnamese-SBERT Encoder] ────────────► (768-dimensional dense vector)
                                │
                                ▼
                [PostgreSQL 16 + pgvector (IVFFlat)] ──► (Cosine Distance <=>, Top-50 Candidates)
                                │
                                ▼
                [Hybrid Keyword Boosting Reranker] ────► (Score = min(CosSim + 0.28 * MatchRatio, 0.98))
                                │
                                ▼
                 [Top-2 Legal Articles + Citations]


### Key Technical Components
* **Vietnamese Word Segmentation**: Uses `underthesea` to preserve compound legal terms (e.g., *vượt đèn đỏ*, *mũ bảo hiểm*, *nồng độ cồn*) prior to encoding.
* **Dense Vector Embedding**: Leverages `keepitreal/vietnamese-sbert` to map queries and 507 legal articles into a 768-dimensional semantic space.
* **Vector Database**: Powered by `PostgreSQL 16` with the `pgvector` extension, utilizing an `IVFFlat` index (`lists=10`) and Cosine Distance (`<=>`) for sub-10ms CPU retrieval.
* **Hybrid Reranking**: Combines semantic similarity with exact keyword matching (+0.28 max boost, capped at 0.98) to prioritize exact legal provisions.

---

## 📊 Retrieval Evaluation Benchmark (N = 24)

Evaluated on a domain test set of 24 real-world Vietnamese traffic law queries comparing pure dense retrieval against the hybrid reranking approach:

| Retrieval Method | Recall@1 | Recall@2 | Recall@5 | MRR |
| :--- | :---: | :---: | :---: | :---: |
| **Pure SBERT (Dense Search)** | 54.2% | 87.5% | 91.7% | 0.719 |
| **Hybrid (SBERT + Keyword Boost)** | **87.5% (+33.3%)** | **100.0%** | **100.0%** | **0.938** |

> *Note: Because the frontend displays `TOP_K = 2` results per query, achieving **100.0% Recall@2** guarantees that the exact legal provision appears in the user's interface across all evaluated queries.*

---

## 🚀 Quick Start (Docker Compose)

### Prerequisites
* Docker & Docker Compose installed
* At least 4GB RAM available for the embedding model

### Installation & Deployment

1. **Clone the repository**

bash
git clone https://github.com/dinh412982-beep/2026_AI-Course_Ph-m-C-ng-nh.git
cd 2026_AI-Course_Ph-m-C-ng-nh

2. **Start all services (Frontend, Flask Backend, PostgreSQL + pgvector)**

bash
docker-compose up --build -d

3. **Initialize & Seed Vector Database** *(if not pre-seeded)*

bash
docker-compose exec backend python prepare_data.py

4. **Access the Application**
* **Web UI**: `http://localhost:80` (or configured Nginx port)
* **API Endpoint**: `POST http://localhost:5000/api/chat`

---

## 💻 Demo & Interface

| Query Interface | Legal Citation & Confidence Score |
| :---: | :---: |
| ![Query Interface](background.png) | ![Legal Citation & Confidence Score](chat.png) |

---

## 🔮 Future Roadmap

* [ ] **LLM Integration (Full RAG)**: Replace template-based `build_answer()` with an LLM synthesis layer (Gemini / OpenAI API) using strict context grounding to summarize multi-violation penalties.
* [ ] **Query Decomposition**: Split complex multi-violation queries into atomic sub-queries before retrieval.
* [ ] **Typo Tolerance**: Integrate fuzzy matching / phonetic normalization before keyword boosting.