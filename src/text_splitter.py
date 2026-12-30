
from typing import List, Dict, Any


def split_documents(
    documents: List[Dict[str, Any]],
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> List[Dict[str, Any]]:
    """
    Split extracted document text into overlapping chunks.

    Args:
        documents: Output from document_loader.py
        chunk_size: Maximum characters in each chunk.
        chunk_overlap: Number of overlapping characters.

    Returns:
        List of chunks with source metadata.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")

    if chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be smaller than chunk_size."
        )

    chunks = []

    step = chunk_size - chunk_overlap

    for document in documents:

        text = document["page_content"]
        metadata = document["metadata"]

        start = 0
        chunk_number = 0

        while start < len(text):

            end = start + chunk_size
            chunk_text = text[start:end].strip()

            if chunk_text:

                chunks.append({
                    "page_content": chunk_text,
                    "metadata": {
                        "source": metadata["source"],
                        "page": metadata["page"],
                        "chunk_id": chunk_number
                    }
                })

                chunk_number += 1

            start += step

    return chunks
