from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

# 1. Read the PDF file
reader = PdfReader("sample.pdf")
documents = []

for page_num, page in enumerate(reader.pages):
    text = page.extract_text()
    if text:
        documents.append({
            "text": text,
            "source": "sample.pdf",
            "page": page_num + 1,  # Page numbering starts from 1
        })

print(f"Total pages read: {len(documents)}")

# 2. Split text into smaller chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,  # Each chunk will be around 500 characters
    chunk_overlap=50,  # Small overlap to preserve context between chunks
)

chunks = []
for doc in documents:
    split_texts = splitter.split_text(doc["text"])
    for chunk_text in split_texts:
        chunks.append({
            "text": chunk_text,
            "source": doc["source"],
            "page": doc["page"],
        })

print(f"Total chunks created: {len(chunks)}")
print("\n--- First Chunk Preview ---")
print(chunks[0])