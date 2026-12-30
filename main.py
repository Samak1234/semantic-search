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

# Accept a search query from the user
query = input("Enter your search query: ").strip()

# Load the pretrained model
print("Loading model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# Convert documents into numerical vectors
document_embeddings = model.encode(documents)

# Convert search query into a numerical vector
query_embedding = model.encode(query)

# Display embedding dimensions
print("Document shape:", document_embeddings.shape)
print("Query shape:", query_embedding.shape)

# Calculate cosine similarity between query and documents
scores = util.cos_sim(query_embedding, document_embeddings)

# Display similarity scores
print("Similarity scores:", scores)

# Sort document indices from highest to lowest similarity
ranked_indices = scores[0].argsort(descending=True)

# Display the search query
print("\nSearch Query:", query)

# Display top 3 relevant documents
print("\nTop 3 Search Results:")

for index in ranked_indices[:3]:
    # Extract similarity score
    score = scores[0][index].item()

    # Print document with rounded similarity score
    print(f"{documents[index]} | Score: {score:.4f}")