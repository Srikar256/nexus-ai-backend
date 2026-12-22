import os

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pinecone import Pinecone

# --------------------------------------------------
# Environment
# --------------------------------------------------

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
CF_ACCOUNT_ID = os.getenv("CF_ACCOUNT_ID")
CF_API_TOKEN = os.getenv("CF_API_TOKEN")

if not PINECONE_API_KEY:
    raise RuntimeError("PINECONE_API_KEY is not set")

if not CF_ACCOUNT_ID:
    raise RuntimeError("CF_ACCOUNT_ID is not set")

if not CF_API_TOKEN:
    raise RuntimeError("CF_API_TOKEN is not set")


# --------------------------------------------------
# FastAPI
# --------------------------------------------------

app = FastAPI(title="Nexus AI Semantic Search")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# Pinecone
# --------------------------------------------------

print("Connecting to Pinecone...")

pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index("semantic-search")

print("Connected to Pinecone successfully.")


# --------------------------------------------------
# Cloudflare Workers AI
# --------------------------------------------------

CF_MODEL = "@cf/baai/bge-small-en-v1.5"
CF_EMBED_URL = (
    f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai/run/{CF_MODEL}"
)

print(f"Cloudflare Workers AI model configured: {CF_MODEL}")


# --------------------------------------------------
# Helpers
# --------------------------------------------------


def parse_float(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def parse_int(value) -> int | None:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


# --------------------------------------------------
# Search endpoint
# --------------------------------------------------


@app.get("/search")
def search_database(
    q: str,
    min_rating: float = 0.0,
    min_year: int = 0,
    sort_by: str = "match",
):

    if not q or not q.strip():
        raise HTTPException(status_code=400, detail="Search query cannot be empty.")

    try:
        # BGE query instruction
        formatted_query = (
            "Represent this sentence for searching relevant passages: " + q.strip()
        )

        print(f"Generating embedding for: {q}")

        # Generate embedding using Cloudflare Workers AI
        response = httpx.post(
            CF_EMBED_URL,
            headers={"Authorization": f"Bearer {CF_API_TOKEN}"},
            json={
                "text": [formatted_query],
                "pooling": "cls",
            },
            timeout=30.0,
        )
        response.raise_for_status()

        data = response.json()
        query_vector = data["result"]["data"][0]

        print(f"Embedding generated. Dimensions: {len(query_vector)}")

    except Exception as e:  # noqa: BLE001
        print(f"Cloudflare embedding error: {e}")

        raise HTTPException(
            status_code=500, detail="Failed to generate search embedding."
        )

    # --------------------------------------------------
    # Pinecone search (fetch wider pool for filtering)
    # --------------------------------------------------

    try:
        has_filters = min_rating > 0 or min_year > 0 or sort_by != "match"
        result = index.query(
            vector=query_vector,
            top_k=30 if has_filters else 5,
            include_metadata=True,
        )

    except Exception as e:  # noqa: BLE001
        print(f"Pinecone search error: {e}")

        raise HTTPException(status_code=500, detail="Failed to search Pinecone.")

    # --------------------------------------------------
    # Filter, format, and sort results
    # --------------------------------------------------

    matches = []

    for match in result.get("matches", []):
        metadata = match.get("metadata", {})
        raw_year = metadata.get("year", "Unknown")
        raw_rating = metadata.get("rating", "Unknown")

        year_num = parse_int(raw_year)
        rating_num = parse_float(raw_rating)

        if min_rating > 0 and (rating_num is None or rating_num < min_rating):
            continue
        if min_year > 0 and (year_num is None or year_num < min_year):
            continue

        matches.append(
            {
                "title": metadata.get("title", "Unknown"),
                "description": metadata.get("description", "Unknown"),
                "genre": metadata.get("genre", "Unknown"),
                "year": raw_year,
                "rating": raw_rating,
                "similarity_score": round(match.get("score", 0), 4),
            }
        )

    if sort_by == "rating":
        matches.sort(
            key=lambda x: parse_float(x["rating"]) or 0.0,
            reverse=True,
        )
    elif sort_by == "year":
        matches.sort(
            key=lambda x: parse_int(x["year"]) or 0,
            reverse=True,
        )

    return {
        "search_query": q,
        "top_matches": matches[:5],
    }
