
from typing import List, Dict, Any

from src.document_loader import load_pdf
from src.text_splitter import split_documents
from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore
from src.retriever import Retriever
from src.llm_handler import LLMHandler


class RAGPipeline:

    def __init__(self, pdf_path: str):

        # Step 1: Load PDF document
        print("Loading PDF document...")
        documents = load_pdf(pdf_path)

        # Step 2: Split documents into chunks
        print("Splitting documents into chunks...")
        self.chunks = split_documents(
            documents,
            chunk_size=1000,
            chunk_overlap=200
        )

        if not self.chunks:
            raise ValueError("No document chunks were generated.")

        # Step 3: Initialize embedding model
        print("Loading embedding model...")
        self.embedding_model = EmbeddingModel()

        # Step 4: Generate embeddings
        print("Generating document embeddings...")
        texts = [
            chunk["page_content"] for chunk in self.chunks
        ]

        embeddings = self.embedding_model.generate_embeddings(texts)

        # Step 5: Initialize FAISS vector store
        print("Creating FAISS vector store...")
        dimension = embeddings.shape[1]

        self.vector_store = VectorStore(dimension=dimension)

        self.vector_store.add_documents(
            embeddings=embeddings,
            documents=self.chunks
        )

        # Step 6: Initialize retriever
        print("Initializing retriever...")
        self.retriever = Retriever(
            embedding_model=self.embedding_model,
            vector_store=self.vector_store
        )

        # Step 7: Initialize LLM
        print("Initializing language model...")
        self.llm = LLMHandler()

        print("RAG pipeline initialized successfully!")

    def answer_question(
        self,
        query: str,
        top_k: int = 3
    ) -> Dict[str, Any]:

        if not query or not query.strip():
            raise ValueError("Question cannot be empty.")

        # Retrieve relevant document chunks
        retrieved_documents = self.retriever.retrieve(
            query=query,
            top_k=top_k
        )

        # Generate answer using retrieved context
        answer = self.llm.generate_answer(
            query=query,
            retrieved_documents=retrieved_documents
        )

        # Prepare source references
        sources = []

        for document in retrieved_documents:
            sources.append({
                "source": document["metadata"].get(
                    "source", "Unknown"
                ),
                "page": document["metadata"].get(
                    "page", "Unknown"
                ),
                "chunk_id": document["metadata"].get(
                    "chunk_id", "Unknown"
                ),
                "similarity_score": document.get(
                    "similarity_score", 0.0
                )
            })

        return {
            "question": query,
            "answer": answer,
            "sources": sources
        }
