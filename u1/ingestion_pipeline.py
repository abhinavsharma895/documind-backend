from u1.pdf_loader import load_pdf
from u1.docx_loader import load_docx
from u1.web_loader import load_webpage


def load_uploaded_file(uploaded_file):
    """
    Automatically identify and load PDF or DOCX files.
    """

    filename = uploaded_file.name
    extension = filename.lower().rsplit(".", 1)[-1]

    # Reset file pointer before reading
    uploaded_file.seek(0)

    if extension == "pdf":
        documents = load_pdf(uploaded_file)

    elif extension == "docx":
        documents = load_docx(uploaded_file)

    else:
        raise ValueError(
            f"Unsupported file format: .{extension}"
        )

    # Standardize metadata
    for doc in documents:
        doc.metadata["source"] = filename
        doc.metadata["file_type"] = extension

    return documents


def load_url(url):
    """
    Load a webpage and standardize its metadata.
    """

    documents = load_webpage(url)

    for doc in documents:
        doc.metadata["source"] = url
        doc.metadata["file_type"] = "webpage"

    return documents


def load_all_sources(uploaded_files=None, urls=None):
    """
    Load multiple PDFs, DOCX files and webpages
    into a common list of LangChain Documents.
    """

    all_documents = []

    uploaded_files = uploaded_files or []
    urls = urls or []

    # Load uploaded files
    for uploaded_file in uploaded_files:
        documents = load_uploaded_file(uploaded_file)
        all_documents.extend(documents)

    # Load webpages
    for url in urls:
        url = url.strip()

        if not url:
            continue

        documents = load_url(url)
        all_documents.extend(documents)

    return all_documents
