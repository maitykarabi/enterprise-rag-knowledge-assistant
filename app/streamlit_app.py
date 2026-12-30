
import streamlit as st
import tempfile
import os

from src.rag_pipeline import RAGPipeline


# Page configuration
st.set_page_config(
    page_title="Enterprise RAG Knowledge Assistant",
    page_icon="📚",
    layout="wide"
)

# Application title
st.title("📚 Enterprise RAG Knowledge Assistant")

st.write(
    "Upload a PDF document and ask questions using "
    "Retrieval Augmented Generation."
)

st.divider()

# Initialize session state
if "rag_pipeline" not in st.session_state:
    st.session_state.rag_pipeline = None

if "uploaded_file_name" not in st.session_state:
    st.session_state.uploaded_file_name = None


# Sidebar
st.sidebar.header("Document Management")

uploaded_file = st.sidebar.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)


# Process uploaded document
if uploaded_file is not None:

    if uploaded_file.name != st.session_state.uploaded_file_name:

        with st.spinner("Processing document..."):

            temp_path = None

            try:
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".pdf"
                ) as temp_file:

                    temp_file.write(uploaded_file.getvalue())
                    temp_path = temp_file.name

                pipeline = RAGPipeline(pdf_path=temp_path)

                st.session_state.rag_pipeline = pipeline
                st.session_state.uploaded_file_name = uploaded_file.name

                st.sidebar.success("Document processed successfully!")

            except Exception as error:
                st.session_state.rag_pipeline = None
                st.session_state.uploaded_file_name = None
                st.sidebar.error("Processing failed: {}".format(error))

            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)


# Main question-answering interface
st.subheader("Ask your document")

question = st.text_input(
    "Enter your question",
    placeholder="Example: What are the key findings in this document?"
)

if st.button("Generate Answer", type="primary"):

    if st.session_state.rag_pipeline is None:
        st.warning("Please upload a PDF document first.")

    elif not question.strip():
        st.warning("Please enter a question.")

    else:

        with st.spinner("Searching documents and generating answer..."):

            try:
                result = st.session_state.rag_pipeline.answer_question(
                    query=question,
                    top_k=3
                )

                st.subheader("Generated Answer")
                st.write(result["answer"])

                st.subheader("Source References")

                for source in result["sources"]:

                    with st.expander(
                        "Page {} | Chunk {}".format(
                            source["page"],
                            source["chunk_id"]
                        )
                    ):

                        st.write("Source:", source["source"])

                        st.write(
                            "Similarity Score: {:.4f}".format(
                                source["similarity_score"]
                            )
                        )

            except Exception as error:
                st.error("Unable to generate answer: {}".format(error))
