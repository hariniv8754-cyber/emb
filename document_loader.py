from pathlib import Path
from pypdf import PdfReader


def load_documents(folder="documents"):
    documents = []

    folder_path = Path(folder)

    for file_path in folder_path.iterdir():

        text = ""

        if file_path.suffix.lower() in [".txt", ".md"]:
            text = file_path.read_text(
                encoding="utf-8",
                errors="ignore"
            )

        elif file_path.suffix.lower() == ".pdf":
            reader = PdfReader(str(file_path))

            for page in reader.pages:
                text += page.extract_text() or ""

        if text.strip():
            documents.append({
                "source": file_path.name,
                "text": text
            })

    return documents


def split_into_chunks(text, chunk_size=800, overlap=120):
    chunks = []

    start = 0

    while start < len(text):
        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks