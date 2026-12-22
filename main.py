import os
import time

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
RAWG_API_KEY = os.getenv("RAWG_API_KEY", "").strip()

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

ALLOWED_ORIGINS = [
    "https://nexus-ai-frontend-lac.vercel.app",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "OPTIONS"],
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
print(f"RAWG enrichment configured: {bool(RAWG_API_KEY)}")


# --------------------------------------------------
# In-memory TTL Caches
# --------------------------------------------------

CACHE_TTL_SECONDS = 600
CACHE_MAX_SIZE = 100
RAWG_CACHE_TTL_SECONDS = 86400
RAWG_CACHE_MAX_SIZE = 300

search_cache: dict[tuple, tuple[float, dict]] = {}
rawg_cache: dict[str, tuple[float, dict]] = {}


def get_cached_result(cache_key: tuple) -> dict | None:
    entry = search_cache.get(cache_key)
    if not entry:
        return None
    cached_at, payload = entry
    if time.time() - cached_at > CACHE_TTL_SECONDS:
        search_cache.pop(cache_key, None)
        return None
    return payload


def set_cached_result(cache_key: tuple, payload: dict) -> None:
    if len(search_cache) >= CACHE_MAX_SIZE:
        oldest_key = min(search_cache, key=lambda k: search_cache[k][0])
        search_cache.pop(oldest_key, None)
    search_cache[cache_key] = (time.time(), payload)


def get_cached_rawg(title_key: str) -> dict | None:
    entry = rawg_cache.get(title_key)
    if not entry:
        return None
    cached_at, payload = entry
    if time.time() - cached_at > RAWG_CACHE_TTL_SECONDS:
        rawg_cache.pop(title_key, None)
        return None
    return payload


def set_cached_rawg(title_key: str, payload: dict) -> None:
    if len(rawg_cache) >= RAWG_CACHE_MAX_SIZE:
        oldest_key = min(rawg_cache, key=lambda k: rawg_cache[k][0])
        rawg_cache.pop(oldest_key, None)
    rawg_cache[title_key] = (time.time(), payload)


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


def fetch_rawg_details(title: str) -> dict:
    empty_details = {
        "image_url": "",
        "metacritic": None,
        "released": "",
        "platforms": [],
        "screenshots": [],
        "esrb_rating": "",
        "playtime": None,
    }

    if not RAWG_API_KEY or not title or title == "Unknown":
        return empty_details

    title_key = title.strip().lower()
    cached = get_cached_rawg(title_key)
    if cached is not None:
        return cached

    try:
        response = httpx.get(
            "https://api.rawg.io/api/games",
            params={
                "key": RAWG_API_KEY,
                "search": title,
                "page_size": 1,
            },
            timeout=10.0,
        )
        response.raise_for_status()
        results = response.json().get("results", [])

        if not results:
            set_cached_rawg(title_key, empty_details)
            return empty_details

        game = results[0]
        platforms = [
            item["platform"]["name"]
            for item in game.get("platforms") or []
            if item.get("platform", {}).get("name")
        ]
        screenshots = [
            shot["image"]
            for shot in game.get("short_screenshots") or []
            if shot.get("image")
        ][:4]
        esrb = game.get("esrb_rating") or {}

        details = {
            "image_url": game.get("background_image") or "",
            "metacritic": game.get("metacritic"),
            "released": game.get("released") or "",
            "platforms": platforms[:5],
            "screenshots": screenshots,
            "esrb_rating": esrb.get("name") or "",
            "playtime": game.get("playtime") or None,
        }
        set_cached_rawg(title_key, details)
        return details

    except Exception as e:  # noqa: BLE001
        print(f"RAWG lookup failed for '{title}': {e}")
        return empty_details


# --------------------------------------------------
# Health endpoint
# --------------------------------------------------


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "index": "semantic-search",
        "cache_size": len(search_cache),
        "rawg_cache_size": len(rawg_cache),
        "rawg_enabled": bool(RAWG_API_KEY),
    }


# --------------------------------------------------
# Search endpoint
# --------------------------------------------------


@app.get("/search")
def search_database(
    q: str,
    min_rating: float = 0.0,
    min_year: int = 0,
    sort_by: str = "match",
    exclude_title: str = "",
):
    clean_query = q.strip()
    if not clean_query:
        raise HTTPException(status_code=400, detail="Search query cannot be empty.")

    clean_exclude = exclude_title.strip().lower()
    cache_key = (
        clean_query.lower(),
        min_rating,
        min_year,
        sort_by,
        clean_exclude,
    )

    cached = get_cached_result(cache_key)
    if cached is not None:
        print(f"Cache hit for: {clean_query}")
        return cached

    try:
        formatted_query = (
            "Represent this sentence for searching relevant passages: " + clean_query
        )

        print(f"Generating embedding for: {clean_query}")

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
        has_filters = (
            min_rating > 0 or min_year > 0 or sort_by != "match" or bool(clean_exclude)
        )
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
        title = str(metadata.get("title", "Unknown"))

        if clean_exclude and title.strip().lower() == clean_exclude:
            continue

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
                "title": title,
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

    top_five = matches[:5]
    for item in top_five:
        item.update(fetch_rawg_details(item["title"]))

    payload = {
        "search_query": clean_query,
        "top_matches": top_five,
    }

    set_cached_result(cache_key, payload)
    return payload
