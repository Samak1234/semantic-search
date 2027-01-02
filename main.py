# Import required libraries
from sentence_transformers import SentenceTransformer, util

# Create a dataset of documents
documents = [
    "Python is a programming language",
    "Exercise improves physical health",
    "Freelancing helps generate income",
    "Machine learning is a branch of AI",
    "Eating fruits improves immunity",
    "Investing can help build wealth"
]

# Load the pretrained model once
print("Loading model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# Generate document embeddings once
document_embeddings = model.encode(documents)

# Display document embedding dimensions
print("Document embeddings:", document_embeddings.shape)


# Reusable semantic search function
def search(query: str, top_k: int = 3, threshold: float = 0.3):

    # Step 1: Receive the search query
    print("\n1. Query received:", query)

    # Step 2: Convert query into a numerical vector
    query_embedding = model.encode(query)
    print("2. Embedding shape:", query_embedding.shape)

    # Step 3: Calculate cosine similarity
    scores = util.cos_sim(query_embedding, document_embeddings)[0]
    print("3. Similarity scores:", scores)

    # Step 4: Rank documents by similarity
    ranked_indices = scores.argsort(descending=True)
    print("4. Ranked indices:", ranked_indices)

    # Step 5: Retrieve top K results
    results = []

    # Iterate through the top K ranked documents
    for index in ranked_indices[:top_k]:

        # Extract similarity score
        score = scores[index].item()

        # Stop when similarity falls below threshold
        if score < threshold:
            break

        # Store eligible documents and scores
        results.append({
            "document": documents[index],
            "score": round(score, 4)
        })

    # Display final results
    print("5. Results returned:", results)

    # Return results to FastAPI
    return results


# Allow standalone execution through terminal
if __name__ == "__main__":
    query = input("Enter your search query: ").strip()
    search(query)