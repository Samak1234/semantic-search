from sentence_transformers import SentenceTransformer, util

# Dataset
documents = [
    "Python is a programming language",
    "Exercise improves physical health",
    "Freelancing helps generate income",
    "Machine learning is a branch of AI",
    "Eating fruits improves immunity",
    "Investing can help build wealth"
]

# Load model once
model = SentenceTransformer("all-MiniLM-L6-v2")

# Generate document embeddings once
document_embeddings = model.encode(documents)

# Reusable search function
def search(query: str, top_k: int = 3):

    # Convert query into a vector
    query_embedding = model.encode(query)

    # Calculate similarity
    scores = util.cos_sim(query_embedding, document_embeddings)[0]

    # Rank documents
    ranked_indices = scores.argsort(descending=True)

    # Store matching documents
    results = []

    for index in ranked_indices[:top_k]:
        results.append({
            "document": documents[index],
            "score": round(scores[index].item(), 4)
        })

    # Return structured results
    return results


# Run only when executed directly
if __name__ == "__main__":
    query = input("Enter your search query: ")
    print(search(query))