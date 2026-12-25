import os
import pickle
import faiss
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# 1. Read and chunk the PDF
reader = PdfReader("sample.pdf")
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

chunks = []
for page_num, page in enumerate(reader.pages):
    text = page.extract_text()
    if text:
        for chunk_text in splitter.split_text(text):
            chunks.append({
                "text": chunk_text,
                "source": "sample.pdf",
                "page": page_num + 1,
            })

print(f"Total chunks ready for database: {len(chunks)}")

# 2. Load free local Embedding Model (converts text to vectors)
print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

texts = [c["text"] for c in chunks]
embeddings = model.encode(texts)
embeddings = np.array(embeddings).astype("float32")

# 3. Create FAISS Vector Index and add embeddings
dimension = embeddings.shape[1]  # 384 dimensions for MiniLM
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# 4. Save Vector Index and Metadata permanently to disk
os.makedirs("vector_store", exist_ok=True)
faiss.write_index(index, "vector_store/faiss_index.bin")

with open("vector_store/metadata.pkl", "wb") as f:
    pickle.dump(chunks, f)

print("All chunks and vectors successfully saved to disk!")

# 5. Test semantic search with a sample query
query = "What is this document about?"
query_vector = np.array(model.encode([query])).astype("float32")

distances, indices = index.search(query_vector, k=2)

print("\n--- Top Search Result Preview ---")
best_chunk = chunks[indices[0][0]]
print(f"Text: {best_chunk['text'][:200]}...")
print(f"Source Info: {best_chunk['source']} | Page {best_chunk['page']}")
