
from typing import List, Dict, Any

from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore


class Retriever:
    """
    Retrieve relevant document chunks using
    Sentence Transformer embeddings and FAISS.
    """

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_store: VectorStore
    ):
        self.embedding_model = embedding_model
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        top_k: int = 3
    ) -> List[Dict[str, Any]]:
        """
        Retrieve the most relevant document chunks.
        """

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        # Convert user question into an embedding.
        query_vector = self.embedding_model.generate_embeddings(
            [query.strip()]
        )

        # Search FAISS for similar document chunks.
        results = self.vector_store.search(
            query_vector,
            top_k=top_k
        )

        return results
