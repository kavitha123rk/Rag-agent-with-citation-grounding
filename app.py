import streamlit as st

from document_processor import (
    extract_text_from_pdf,
    split_text_into_chunks
)

from embedding_engine import (
    create_embeddings,
    search_similar_chunks
)

from llm_engine import generate_answer
from evaluation_engine import evaluate_answer
from report_generator import generate_evaluation_report


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="CiteWise AI",
    page_icon="📚",
    layout="wide"
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "documents" not in st.session_state:
    st.session_state.documents = {}

if "chat_history" not in st.session_state:
    st.session_state.chat_history = {}


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("📚 CiteWise AI")

st.sidebar.caption(
    "RAG-Based Hallucination Reduction System"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Document Chat",
        "Evaluation",
        "Documents"
    ]
)


# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

if page == "Overview":

    st.title("CiteWise AI")

    st.subheader(
        "RAG-Based Hallucination Reduction System"
    )

    st.write(
        "Upload a PDF, ask questions about its content, "
        "and receive answers grounded in retrieved document passages."
    )

    total_documents = len(
        st.session_state.documents
    )

    total_answers = sum(
        len([
            message
            for message in history
            if message.get("role") == "assistant"
        ])
        for history in st.session_state.chat_history.values()
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Uploaded Documents",
            total_documents
        )

    with col2:
        st.metric(
            "Generated Answers",
            total_answers
        )

    with col3:
        st.metric(
            "Evaluation Metrics",
            "2"
        )

    st.markdown("---")

    st.subheader("How CiteWise AI Works")

    st.markdown("""
    1. Upload a PDF document.
    2. Extract text from the document.
    3. Split the document into smaller chunks.
    4. Convert chunks into embeddings.
    5. Retrieve relevant passages for the question.
    6. Generate an answer using retrieved context.
    7. Evaluate citation coverage and context overlap.
    8. Download the evaluation results.
    """)

    st.info(
        "CiteWise AI aims to reduce unsupported answers "
        "by grounding responses in document passages."
    )


# --------------------------------------------------
# DOCUMENT CHAT
# --------------------------------------------------

elif page == "Document Chat":

    st.title("💬 Document Chat")

    uploaded_file = st.file_uploader(
        "Upload a PDF document",
        type=["pdf"]
    )

    if uploaded_file is not None:

        document_name = uploaded_file.name

        if document_name not in st.session_state.documents:

            with st.spinner(
                "Processing your PDF document..."
            ):

                pages = extract_text_from_pdf(
                    uploaded_file
                )

                chunks = split_text_into_chunks(
                    pages
                )

                if not chunks:

                    st.error(
                        "No readable text was found in this PDF. "
                        "Please try a text-based PDF."
                    )

                else:

                    chunk_texts = [
                        chunk["text"]
                        for chunk in chunks
                    ]

                    embeddings = create_embeddings(
                        chunk_texts
                    )

                    st.session_state.documents[
                        document_name
                    ] = {
                        "pages": pages,
                        "chunks": chunks,
                        "embeddings": embeddings
                    }

                    st.session_state.chat_history[
                        document_name
                    ] = []

                    st.success(
                        f"Successfully processed {document_name}"
                    )

    if st.session_state.documents:

        selected_document = st.selectbox(
            "Choose a document",
            list(
                st.session_state.documents.keys()
            )
        )

        document_data = st.session_state.documents[
            selected_document
        ]

        history = st.session_state.chat_history.setdefault(
            selected_document,
            []
        )

        st.markdown("---")

        # SHOW PREVIOUS MESSAGES

        for message in history:

            with st.chat_message(
                message["role"]
            ):

                st.markdown(
                    message["content"]
                )

                metrics = message.get("metrics")

                if metrics:

                    metric_col1, metric_col2 = st.columns(2)

                    with metric_col1:

                        st.metric(
                            "Citation Coverage",
                            f'{metrics["citation_coverage"]}%'
                        )

                    with metric_col2:

                        st.metric(
                            "Context Overlap",
                            f'{metrics["context_overlap"]}%'
                        )

                sources = message.get("sources")

                if sources:

                    with st.expander(
                        "View retrieved source passages"
                    ):

                        for source_index, source in enumerate(
                            sources,
                            start=1
                        ):

                            st.markdown(
                                f"**Source {source_index} — "
                                f"Page {source['page']}**"
                            )

                            st.write(
                                source["text"]
                            )

                            st.markdown("---")

        # ASK QUESTION

        question = st.chat_input(
            "Ask a question about your PDF..."
        )

        if question:

            with st.chat_message("user"):
                st.markdown(question)

            history.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("assistant"):

                with st.spinner(
                    "Searching document and generating answer..."
                ):

                    retrieved_chunks = search_similar_chunks(
                        question,
                        document_data["chunks"],
                        document_data["embeddings"],
                        top_k=3
                    )

                    answer = generate_answer(
                        question,
                        retrieved_chunks
                    )

                    metrics = evaluate_answer(
                        answer,
                        retrieved_chunks
                    )

                st.markdown(answer)

                metric_col1, metric_col2 = st.columns(2)

                with metric_col1:

                    st.metric(
                        "Citation Coverage",
                        f'{metrics["citation_coverage"]}%'
                    )

                with metric_col2:

                    st.metric(
                        "Context Overlap",
                        f'{metrics["context_overlap"]}%'
                    )

                st.caption(
                    "Context overlap measures word overlap with retrieved "
                    "passages. It does not prove factual accuracy."
                )

                with st.expander(
                    "View retrieved source passages"
                ):

                    for source_index, source in enumerate(
                        retrieved_chunks,
                        start=1
                    ):

                        st.markdown(
                            f"**Source {source_index} — "
                            f"Page {source['page']}**"
                        )

                        st.write(
                            source["text"]
                        )

                        st.markdown("---")

            history.append({
                "role": "assistant",
                "content": answer,
                "sources": retrieved_chunks,
                "metrics": metrics
            })


    else:

        st.info(
            "Upload a PDF document to start asking questions."
        )


# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

elif page == "Evaluation":

    st.title("📊 Answer Evaluation")

    evaluated_answers = []

    for document_name, history in (
        st.session_state.chat_history.items()
    ):

        for message in history:

            if (
                message.get("role") == "assistant"
                and message.get("metrics")
            ):

                evaluated_answers.append({
                    "document": document_name,
                    "answer": message["content"],
                    "metrics": message["metrics"]
                })

    if evaluated_answers:

        total_answers = len(
            evaluated_answers
        )

        average_citation_coverage = sum(
            item["metrics"]["citation_coverage"]
            for item in evaluated_answers
        ) / total_answers

        average_context_overlap = sum(
            item["metrics"]["context_overlap"]
            for item in evaluated_answers
        ) / total_answers

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Evaluated Answers",
                total_answers
            )

        with col2:

            st.metric(
                "Average Citation Coverage",
                f"{average_citation_coverage:.2f}%"
            )

        with col3:

            st.metric(
                "Average Context Overlap",
                f"{average_context_overlap:.2f}%"
            )

        st.markdown("---")

        st.subheader("Evaluation History")

        table_data = []

        for index, item in enumerate(
            evaluated_answers,
            start=1
        ):

            table_data.append({
                "Answer": index,
                "Document": item["document"],
                "Citation Coverage": (
                    f'{item["metrics"]["citation_coverage"]}%'
                ),
                "Context Overlap": (
                    f'{item["metrics"]["context_overlap"]}%'
                ),
                "Retrieved Passages": (
                    item["metrics"]["retrieved_passages"]
                )
            })

        st.dataframe(
            table_data,
            use_container_width=True,
            hide_index=True
        )

        # DOWNLOAD CSV REPORT

        report_csv = generate_evaluation_report(
            evaluated_answers
        )

        st.download_button(
            label="⬇️ Download Evaluation Report",
            data=report_csv,
            file_name="citewise_evaluation_report.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.markdown("---")

        st.info(
            "Citation coverage checks whether answer sentences contain "
            "page citations. Context overlap checks word overlap with "
            "retrieved text. These metrics do not independently verify "
            "factual accuracy."
        )

    else:

        st.info(
            "No evaluated answers yet. Go to Document Chat, "
            "upload a PDF, and ask a question."
        )


# --------------------------------------------------
# DOCUMENTS
# --------------------------------------------------

elif page == "Documents":

    st.title("📄 Your Documents")

    if st.session_state.documents:

        for document_name, document_data in list(
            st.session_state.documents.items()
        ):

            with st.container(border=True):

                st.subheader(
                    document_name
                )

                st.write(
                    f"Pages: {len(document_data['pages'])}"
                )

                st.write(
                    f"Chunks: {len(document_data['chunks'])}"
                )

                if st.button(
                    "Remove Document",
                    key=f"remove_{document_name}"
                ):

                    del st.session_state.documents[
                        document_name
                    ]

                    if document_name in st.session_state.chat_history:

                        del st.session_state.chat_history[
                            document_name
                        ]

                    st.rerun()

    else:

        st.info(
            "No documents uploaded yet."
        )