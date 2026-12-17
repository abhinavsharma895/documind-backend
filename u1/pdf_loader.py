
from pathlib import Path
from io import BytesIO

from pypdf import PdfReader
from langchain_core.documents import Document


def load_pdf(file):
    """
    Extract text from a PDF and return
    structured LangChain Documents.
    """

    documents = []

    # Read uploaded PDF bytes
    pdf_bytes = file.read()

    reader = PdfReader(BytesIO(pdf_bytes))

    filename = getattr(file, "name", "uploaded.pdf")

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""

        # Skip empty pages
        if not text.strip():
            continue

        document = Document(
            page_content=text,
            metadata={
                "source": filename,
                "page": page_number,
                "file_type": "pdf"
            }
        )

        documents.append(document)

    return documents
