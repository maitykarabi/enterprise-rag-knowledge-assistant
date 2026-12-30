
from pathlib import Path
from typing import Any, Union, List, Dict

import fitz


def load_pdf(pdf_path: Union[str, Path]) -> List[Dict[str, Any]]:
    """
    Extract text from a PDF document page by page.
    """

    file_path = Path(pdf_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"PDF file not found: {file_path}"
        )

    if file_path.suffix.lower() != ".pdf":
        raise ValueError("The supplied file must be a PDF.")

    documents = []

    try:
        with fitz.open(file_path) as pdf:

            for page_number, page in enumerate(pdf, start=1):
                page_text = page.get_text("text").strip()

                if not page_text:
                    continue

                documents.append({
                    "page_content": page_text,
                    "metadata": {
                        "source": file_path.name,
                        "page": page_number
                    }
                })

    except fitz.FileDataError as error:
        raise ValueError(
            f"Unable to read PDF: {error}"
        ) from error

    if not documents:
        raise ValueError(
            "No extractable text found in the PDF."
        )

    return documents
