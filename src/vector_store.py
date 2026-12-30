
from typing import List, Dict, Any

import faiss
import numpy as np


class VectorStore:
    """
    FAISS-based vector database for document chunks.
    """

    def __init__(self, dimension: int):
        if dimension <= 0:
            raise ValueError("Dimension must be positive.")

        self.dimension = dimension

        # Inner product works as cosine similarity
        # because embeddings are normalized.
        self.index = faiss.IndexFlatIP(dimension)

        self.documents = []

    def add_documents(
        self,
        embeddings: np.ndarray,
        documents: List[Dict[str, Any]]
    ) -> None:

        if len(embeddings) != len(documents):
            raise ValueError(
                "Number of embeddings and documents must match."
            )

        if len(documents) == 0:
            raise ValueError("No documents provided.")

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        )

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D array.")

        if embeddings.shape[1] != self.dimension:
            raise ValueError("Embedding dimension mismatch.")

        if not np.isfinite(embeddings).all():
            raise ValueError("Embeddings contain invalid values.")

        self.index.add(embeddings)
        self.documents.extend(documents)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 3
    ) -> List[Dict[str, Any]]:

        if self.index.ntotal == 0:
            raise ValueError("Vector store is empty.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
        )

        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        if query_embedding.shape != (1, self.dimension):
            raise ValueError("Invalid query embedding shape.")

        if not np.isfinite(query_embedding).all():
            raise ValueError("Query embedding contains invalid values.")

        # Retrieve no more than the number of stored vectors.
        k = min(top_k, self.index.ntotal)

        scores, indices = self.index.search(
            query_embedding,
            k
        )

        results = []

        for score, idx in zip(scores[0], indices[0]):

            if idx < 0:
                continue

            result = self.documents[int(idx)].copy()

            result["similarity_score"] = float(score)

            results.append(result)

        return results

    def save(self, path: str) -> None:
        faiss.write_index(self.index, path)

    def load(self, path: str) -> None:
        loaded_index = faiss.read_index(path)

        if loaded_index.d != self.dimension:
            raise ValueError("Loaded index dimension mismatch.")

        self.index = loaded_index
