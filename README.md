# Enterprise RAG Knowledge Assistant

An enterprise-oriented Retrieval-Augmented Generation (RAG) application that enables users to interact with PDF documents using natural language. The system combines semantic search, vector similarity retrieval, and a locally hosted Large Language Model (LLM) to generate context-grounded answers with source references.

## Project Overview

Organizations maintain large volumes of unstructured information in documents, reports, policies, and knowledge repositories. Finding relevant information manually can be time-consuming.

This project demonstrates an AI-powered document question-answering solution using Retrieval-Augmented Generation (RAG).

Users can upload PDF documents, ask questions in natural language, and receive answers generated using relevant document passages rather than relying solely on the LLM's pre-trained knowledge.

## Key Features

- PDF document ingestion and text extraction.
- Text chunking with configurable chunk size and overlap.
- Semantic embeddings using Sentence Transformers.
- Vector similarity search using FAISS.
- Context-based information retrieval.
- Local LLM integration using Ollama and Qwen 2.5 (1.5B).
- Natural-language question answering.
- Source references including document name and page number.
- Interactive Streamlit web interface.
- Local execution without requiring a paid LLM API.

## System Architecture

```text
              User
               |
               v
       Streamlit Interface
               |
               v
        PDF Document Upload
               |
               v
        Document Loader
               |
               v
          Text Splitter
               |
               v
       Embedding Generation
       (Sentence Transformers)
               |
               v
         FAISS Vector Store
               |
               v
          User Question
               |
               v
       Query Embedding
               |
               v
        Semantic Retrieval
               |
               v
      Retrieved Document Chunks
               |
               v
       Context Construction
               |
               v
        Ollama + Qwen LLM
               |
               v
       Context-Grounded Answer
               |
               v
      Answer + Source References
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| PDF Processing | PyMuPDF |
| Text Embeddings | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | FAISS |
| Large Language Model | Qwen 2.5 (1.5B) |
| Local LLM Runtime | Ollama |
| Environment Management | Python Virtual Environment |
| Testing | Pytest |

## Project Structure

```text
enterprise-rag-knowledge-assistant/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   └── documents/
│
├── docs/
│   ├── architecture.md
│   └── screenshots/
│
├── evaluation/
│   ├── evaluate_rag.py
│   └── test_questions.json
│
├── notebooks/
│
├── src/
│   ├── document_loader.py
│   ├── text_splitter.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── llm_handler.py
│   └── rag_pipeline.py
│
├── tests/
│   └── test_rag.py
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/enterprise-rag-knowledge-assistant.git

cd enterprise-rag-knowledge-assistant
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Install and configure Ollama

Download Ollama:

https://ollama.com/download

Download the language model:

```bash
ollama pull qwen2.5:1.5b
```

Verify the model:

```bash
ollama run qwen2.5:1.5b
```

### 5. Run the application

From the project root:

```bash
python -m streamlit run app/streamlit_app.py
```

Open the local application:

```text
http://localhost:8501
```

## How to Use

1. Launch the Streamlit application.
2. Upload a PDF document through the sidebar.
3. Wait for document processing and embedding generation.
4. Enter a question related to the uploaded document.
5. Click **Generate Answer**.
6. Review the generated answer.
7. Expand the source references to inspect the retrieved document pages and similarity scores.

## Example Interaction

**Sample document content:**

"The company offers 24 days of annual paid leave to its full-time employees."

**Question:**

How many annual paid leave days are offered?

**Expected answer:**

The company offers 24 days of annual paid leave to full-time employees.

**Source reference:**

- Document: employee_handbook.pdf
- Page: 5

*This is an illustrative example, not a measured evaluation result.*

## Evaluation Strategy

The system can be evaluated using the following dimensions:

| Evaluation Dimension | Description |
|---|---|
| Retrieval Relevance | Whether retrieved chunks contain information relevant to the question |
| Answer Correctness | Whether generated answers match the source documents |
| Faithfulness | Whether answers are supported by retrieved context |
| Source Attribution | Whether the cited document and page are correct |
| Response Latency | Time taken to retrieve context and generate an answer |

Quantitative evaluation results will be added after completing the evaluation experiments.

## Engineering Considerations

- Uses local LLM inference through Ollama.
- Uses normalized embeddings and FAISS inner-product similarity search.
- Includes document metadata for source attribution.
- Uses a context-grounded prompt to reduce unsupported answers.
- Keeps uploaded PDF files outside version control.
- Uses a modular architecture to separate ingestion, retrieval, and generation components.

## Current Limitations

- Initial implementation supports PDF documents.
- The basic text splitter uses character-based chunking.
- FAISS persistence and metadata synchronization need further development.
- The application currently processes one uploaded PDF at a time.
- Retrieval and answer quality require systematic benchmarking.
- The local model's response quality and speed depend on available hardware.

## Future Enhancements

- Persistent vector storage and document indexing.
- Support for multiple PDF documents.
- Hybrid search combining keyword and semantic retrieval.
- Reranking for improved retrieval relevance.
- RAG evaluation using faithfulness and answer relevance metrics.
- Conversation history and multi-turn question answering.
- Authentication and role-based access control.
- Docker-based deployment.
- Cloud deployment and monitoring.
- Improved observability and performance optimization.

## Skills Demonstrated

Python | Generative AI | Retrieval-Augmented Generation | Large Language Models | Natural Language Processing | Semantic Search | Vector Databases | FAISS | Sentence Transformers | Prompt Engineering | Streamlit | Software Engineering

## Author

**Karabi Maity**

Data Science | Machine Learning | Generative AI | NLP

- LinkedIn: https://www.linkedin.com/in/karabimaity
- GitHub: https://github.com/maitykarabi

---

**Disclaimer:** This repository is a portfolio project developed for learning and demonstrating practical RAG and Generative AI engineering concepts. It is not presented as a production-certified enterprise system.