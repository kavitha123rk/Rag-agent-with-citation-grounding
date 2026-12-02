from pypdf import PdfReader


def extract_text_from_pdf(pdf_file):
    """
    Extract text from an uploaded PDF file.
    Returns the extracted text and page information.
    """

    reader = PdfReader(pdf_file)

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()

        if text:
            pages.append({
                "page": page_number,
                "text": text
            })

    return pages


def split_text_into_chunks(
    pages,
    chunk_size=500,
    overlap=100
):
    """
    Split extracted PDF text into overlapping chunks.
    Each chunk keeps its original page number.
    """

    chunks = []

    for page_data in pages:
        text = page_data["text"]

        start = 0

        while start < len(text):
            end = start + chunk_size

            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "page": page_data["page"]
                })

            start += chunk_size - overlap

    return chunks