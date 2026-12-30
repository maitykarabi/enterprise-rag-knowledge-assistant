
from typing import List

from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    """
    Generate text embeddings using Sentence Transformers.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2"
    ):
        self.model = SentenceTransformer(model_name)

    def generate_embeddings(
        self,
        texts: List[str]
    ):
        """
        Convert a list of text strings into numerical vectors.
        """

        if not texts:
            raise ValueError("Input texts cannot be empty.")

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        return embeddings
