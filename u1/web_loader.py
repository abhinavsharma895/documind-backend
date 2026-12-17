import requests
from bs4 import BeautifulSoup
from urllib.parse import urlparse
from langchain_core.documents import Document


def load_webpage(url):
    """Extract readable text from a webpage URL."""

    parsed_url = urlparse(url)

    if parsed_url.scheme not in ("http", "https") or not parsed_url.netloc:
        raise ValueError("Please provide a valid HTTP or HTTPS URL.")

    headers = {
        "User-Agent": "DocuMind/1.0"
    }

    response = requests.get(
        url,
        headers=headers,
        timeout=15
    )
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    # Remove unnecessary HTML elements
    for element in soup([
        "script", "style", "nav",
        "footer", "header", "noscript"
    ]):
        element.decompose()

    title = soup.title.get_text(strip=True) if soup.title else "Untitled Page"

    text = soup.get_text(separator="\n", strip=True)

    if not text:
        raise ValueError("No readable text found on this webpage.")

    document = Document(
        page_content=text,
        metadata={
            "source": url,
            "title": title,
            "file_type": "webpage"
        }
    )

    return [document]
