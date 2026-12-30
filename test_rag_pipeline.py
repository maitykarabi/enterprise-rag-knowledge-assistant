
from pathlib import Path
from src.rag_pipeline import RAGPipeline

# Find PDF documents in the project folder
pdf_folder = Path("data/documents")
pdf_files = list(pdf_folder.glob("*.pdf"))

if not pdf_files:
    print("No PDF found!")
    print("Please place a PDF inside data/documents/")
    raise SystemExit(1)

# Use the first available PDF
pdf_path = pdf_files[0]

print("Using PDF:", pdf_path.name)

# Initialize complete RAG pipeline
rag = RAGPipeline(pdf_path=str(pdf_path))

# Ask a question
question = input("\nEnter your question about the PDF: ")

result = rag.answer_question(
    query=question,
    top_k=3
)

print("\n" + "=" * 50)
print("QUESTION:")
print(result["question"])

print("\nGENERATED ANSWER:")
print(result["answer"])

print("\nSOURCE REFERENCES:")

for source in result["sources"]:
    print(
        "File: {}, Page: {}, Chunk: {}, Score: {:.4f}".format(
            source["source"],
            source["page"],
            source["chunk_id"],
            source["similarity_score"]
        )
    )

print("=" * 50)
