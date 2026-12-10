import faiss
import re
import numpy as np
from sentence_transformers import SentenceTransformer

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


# Generate embeddings
def create_embeddings(chunks):

    embeddings = model.encode(
        chunks,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return np.array(embeddings, dtype="float32")


# Create FAISS index
def build_faiss_index(embeddings):

    index = faiss.IndexFlatIP(embeddings.shape[1])

    index.add(embeddings)

    return index


# Search relevant document chunks
# Hybrid search: semantic similarity + keyword matching
def search_similar_chunks(query, index, chunks, top_k=5):

    if not chunks:
        return []

    top_k = min(top_k, len(chunks))

    # Generate query embedding
    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = np.array(query_embedding, dtype="float32")

    # Semantic search
    scores, indices = index.search(query_embedding, len(chunks))

    # Remove common words from the query
    stop_words = {
        "what", "is", "the", "a", "an", "has", "have",
        "did", "do", "does", "how", "when", "where",
        "who", "why", "to", "of", "in", "on", "and"
    }

    query_words = set(re.findall(r"\b\w+\b", query.lower()))
    query_words = query_words - stop_words

    ranked_results = []

    for score, i in zip(scores[0], indices[0]):

        if i < 0:
            continue

        chunk = chunks[i]

        # Keyword matching
        chunk_words = set(re.findall(r"\b\w+\b", chunk.lower()))

        if query_words:
            keyword_score = (
                len(query_words.intersection(chunk_words))
                / len(query_words)
            )
        else:
            keyword_score = 0

        # Combine both scores
        combined_score = (
            0.60 * float(score) +
            0.40 * keyword_score
        )

        ranked_results.append(
            (combined_score, chunk)
        )

    # Rank chunks by combined score
    ranked_results.sort(
        key=lambda item: item[0],
        reverse=True
    )

    results = []

    for score, chunk in ranked_results[:top_k]:
        print(f"Combined Score: {score:.3f}")
        print("RETRIEVED CHUNK:", chunk[:500])
        results.append(chunk)

    return results