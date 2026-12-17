from docx import Document as DocxDocument
from langchain_core.documents import Document

def load_docx(file):
    """Extract text from a DOCX file."""

    docx = DocxDocument(file)
    filename = getattr(file, "name", "uploaded.docx")

    documents = []

    for paragraph_number, paragraph in enumerate(
        docx.paragraphs, start=1
    ):
        text = paragraph.text.strip()

        if not text:
            continue

        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": filename,
                    "paragraph": paragraph_number,
                    "file_type": "docx"
                }
            )
        )
    return documents
