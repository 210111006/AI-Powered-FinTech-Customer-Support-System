import pickle
import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

# 1. Load saved FAISS vector index and metadata from disk
print("Loading saved vector store...")
index = faiss.read_index("vector_store/faiss_index.bin")
with open("vector_store/metadata.pkl", "rb") as f:
    chunks = pickle.load(f)

# 2. Load Embedding model (for Dense Search) & Cross-Encoder (for Reranking)
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# 3. Build BM25 Keyword Search index from all chunk texts
tokenized_corpus = [c["text"].lower().split() for c in chunks]
bm25 = BM25Okapi(tokenized_corpus)


def hybrid_search(query: str, top_k: int = 3):
    # Stage 1: Dense Vector Search (Semantic meaning)
    query_vec = np.array(embed_model.encode([query])).astype("float32")
    _, vector_indices = index.search(query_vec, k=10)
    vector_candidates = set(vector_indices[0].tolist())

    # Stage 2: BM25 Keyword Search (Exact word matching)
    tokenized_query = query.lower().split()
    bm25_scores = bm25.get_scores(tokenized_query)
    bm25_top_indices = np.argsort(bm25_scores)[::-1][:10]
    bm25_candidates = set(bm25_top_indices.tolist())

    # Combine unique candidates from both Vector and BM25 search
    combined_indices = list(vector_candidates.union(bm25_candidates))
    candidate_chunks = [chunks[i] for i in combined_indices]

    # Stage 3: Cross-Encoder Reranking (Score each candidate against the query)
    pairs = [[query, c["text"]] for c in candidate_chunks]
    rerank_scores = reranker.predict(pairs)

    # Sort candidates by highest reranker score
    ranked_results = sorted(
        zip(candidate_chunks, rerank_scores),
        key=lambda x: x[1],
        reverse=True,
    )

    return ranked_results[:top_k]


if __name__ == "__main__":
    test_query = "What is the automotive industry overview?"
    print(f"\nQuery: '{test_query}'")
    top_results = hybrid_search(test_query, top_k=3)

    print("\n--- Top 3 Reranked Results ---")
    for rank, (chunk, score) in enumerate(top_results, start=1):
        print(
            f"\nRank {rank} (Rerank Score: {score:.4f}) | Source:"
            f" {chunk['source']} (Page {chunk['page']})"
        )
        print(f"Text: {chunk['text'][:200]}...")
