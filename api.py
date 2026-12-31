from fastapi import FastAPI, Query

# Import our search function
from main import search

# Initialize FastAPI
app = FastAPI(title="Semantic Search Engine")

# Check whether the API is running
@app.get("/")
def home():
    return {"message": "Semantic Search API is running"}

# Create search endpoint
@app.get("/search")
def search_documents(
    query: str = Query(min_length=1),
    top_k: int = Query(default=3, ge=1, le=6)
):
    # Call our search function
    results = search(query, top_k)

    # Return results as JSON
    return {
        "query": query,
        "results": results
    }