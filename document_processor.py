from pypdf import PdfReader
from docx import Document
import io
from langchain_text_splitters import RecursiveCharacterTextSplitter
import re


def extract_text(uploaded_file):

    file_name = uploaded_file.name.lower()

    # Extract text from PDF
    if file_name.endswith(".pdf"):

        pdf = PdfReader(io.BytesIO(uploaded_file.getvalue()))

        text = ""

        for page in pdf.pages:
            text += page.extract_text() or ""

        return text

    # Extract text from DOCX
    elif file_name.endswith(".docx"):

        doc = Document(io.BytesIO(uploaded_file.getvalue()))

        text = ""

        for paragraph in doc.paragraphs:
            text += paragraph.text + "\n"

        return text

    # Extract text from TXT
    elif file_name.endswith(".txt"):

        return uploaded_file.getvalue().decode(
            "utf-8",
            errors="replace"
        )

    else:
        return "Unsupported file format."
    from langchain_text_splitters import RecursiveCharacterTextSplitter

def split_text(text):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = splitter.split_text(text)

    return chunks

def preprocess_text(text):

    # Remove unnecessary spaces and tabs
    text = re.sub(r'[ \t]+', ' ', text)

    # Preserve paragraph breaks
    text = re.sub(r'\n{3,}', '\n\n', text)

    # Remove leading and trailing spaces
    text = text.strip()

    return text
