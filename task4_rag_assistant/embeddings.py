"""Turn text into vectors."""
import hashlib
import math
import re

from common import config, ollama_client

DIMENSIONS = 1024
STOPWORDS = set("a an and are as at be by can do does for from how i if in is it its my of on "
                "or should that the their this to was what when where which why will with you "
                "me we there has have not".split())


def tokens(text: str) -> list[str]:
    """Lower-cased content words with a very crude plural strip."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w
            for w in words if w not in STOPWORDS]


def _hash_vector(text: str) -> list[float]:
    """Offline mode only: word-overlap vectors. Not semantic (synonyms do not match)."""
    vector = [0.0] * DIMENSIONS
    for word in tokens(text):
        slot = int(hashlib.md5(word.encode()).hexdigest(), 16) % DIMENSIONS
        vector[slot] += 1.0
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


def embed_documents(texts: list[str]) -> list[list[float]]:
    if config.MODE == "offline":
        return [_hash_vector(t) for t in texts]
    # nomic-embed-text is trained to use these task prefixes.
    prefix = "search_document: " if "nomic" in config.EMBED_MODEL else ""
    return ollama_client.embed([prefix + t for t in texts])


def embed_query(text: str) -> list[float]:
    if config.MODE == "offline":
        return _hash_vector(text)
    prefix = "search_query: " if "nomic" in config.EMBED_MODEL else ""
    return ollama_client.embed([prefix + text])[0]
