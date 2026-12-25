import os
import pickle
from dotenv import load_dotenv
import faiss
from groq import Groq
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

# 1. Load secret GROQ_API_KEY from .env file
load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# 2. Load saved FAISS vector index, metadata, and AI models
print("Initializing RAG engine...")
index = faiss.read_index("vector_store/faiss_index.bin")
with open("vector_store/metadata.pkl", "rb") as f:
    chunks = pickle.load(f)

embed_model = SentenceTransformer("all-MiniLM-L6-v2")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

tokenized_corpus = [c["text"].lower().split() for c in chunks]
bm25 = BM25Okapi(tokenized_corpus)


# 3. Multi-Stage Hybrid Retrieval function 
def hybrid_search(query: str, top_k: int = 3):
    query_vec = np.array(embed_model.encode([query])).astype("float32")
    _, vector_indices = index.search(query_vec, k=10)
    vector_candidates = set(vector_indices[0].tolist())

    tokenized_query = query.lower().split()
    bm25_scores = bm25.get_scores(tokenized_query)
    bm25_top_indices = np.argsort(bm25_scores)[::-1][:10]
    bm25_candidates = set(bm25_top_indices.tolist())

    combined_indices = list(vector_candidates.union(bm25_candidates))
    candidate_chunks = [chunks[i] for i in combined_indices]

    pairs = [[query, c["text"]] for c in candidate_chunks]
    rerank_scores = reranker.predict(pairs)

    ranked_results = sorted(
        zip(candidate_chunks, rerank_scores),
        key=lambda x: x[1],
        reverse=True,
    )
    return [chunk for chunk, _ in ranked_results[:top_k]]


# 4. Generate grounded answer with source citations using Groq LLM
def ask_question(query: str):
    top_chunks = hybrid_search(query, top_k=3)

    # Combine top chunks with their source & page info as context
    context_text = ""
    sources = set()
    for c in top_chunks:
        context_text += (
            f"\n[Source: {c['source']}, Page {c['page']}]\n{c['text']}\n"
        )
        sources.add(f"{c['source']} (Page {c['page']})")

    # Strict prompt to prevent AI hallucination
    system_prompt = (
        "You are an enterprise AI assistant. Answer the user's question strictly "
        "using ONLY the provided context below. Do not guess or use outside knowledge. "
        "If the answer is not present in the context, say: "
        "'I could not find this information in the uploaded documents.'"
    )

    user_prompt = f"Context:\n{context_text}\n\nQuestion: {query}"

    response = client.chat.completions.create(
                model="openai/gpt-oss-120b",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,  # Low temperature for factual, grounded answers
    )

    answer = response.choices[0].message.content
    return answer, sorted(list(sources))


if __name__ == "__main__":
    # Test 1: Relevant question from the PDF
    q1 = "What is this document about and what are India's rankings?"
    print(f"\nQuestion 1: {q1}")
    ans1, src1 = ask_question(q1)
    print(f"\nAI Answer:\n{ans1}")
    print(f"\nSources Cited: {', '.join(src1)}")

    print("\n" + "=" * 50)

    # Test 2: Out-of-context question (to test anti-hallucination)
    q2 = "Who won the FIFA World Cup in 2022?"
    print(f"\nQuestion 2: {q2}")
    ans2, src2 = ask_question(q2)
    print(f"\nAI Answer:\n{ans2}")
