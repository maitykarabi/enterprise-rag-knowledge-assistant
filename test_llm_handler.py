
from src.llm_handler import LLMHandler

# Initialize the language model
llm = LLMHandler()

# Simulated retrieved document
retrieved_documents = [
    {
        "page_content": (
            "The company offers 24 days of annual paid leave "
            "to its full-time employees."
        ),
        "metadata": {
            "source": "employee_handbook.pdf",
            "page": 5,
            "chunk_id": 0
        }
    }
]

# Ask a question
question = "How many annual paid leave days are offered?"

answer = llm.generate_answer(
    query=question,
    retrieved_documents=retrieved_documents
)

print("\nQuestion:", question)
print("\nGenerated Answer:", answer)
