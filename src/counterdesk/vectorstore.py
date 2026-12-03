"""Store SOP chunks in Chroma and search them."""
import chromadb
from chromadb.errors import NotFoundError

from counterdesk.knowledge import PROJECT_ROOT, load_sop, prepare_embedding_texts, split_sop
from counterdesk.retrieval import embed

CHROMA_DIR = PROJECT_ROOT / "data" / "chroma"
COLLECTION = "sops"
META_KEYS = ("sop_id", "sop_title", "sop_status", "section", "title")


def get_client():
    """Chroma client that saves to data/chroma on disk."""
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def build_collection() -> int:
    """Delete and rebuild the SOP collection. Returns the number of chunks stored."""
    client = get_client()
    try:
        client.delete_collection(COLLECTION)
    except NotFoundError:
        pass  # first run: nothing to delete yet
    col = client.create_collection(
        COLLECTION, configuration={"hnsw": {"space": "cosine"}}  # default is squared L2
    )
    chunks = split_sop(load_sop())
    col.add(
        ids=[c["id"] for c in chunks],
        embeddings=embed(prepare_embedding_texts(chunks)).tolist(),
        documents=[c["text"] for c in chunks],
        metadatas=[{k: c[k] for k in META_KEYS} for c in chunks],
    )
    return col.count()


def search(query: str, top_k: int = 3) -> list[dict]:
    """Top_k chunks for a question, with similarity = 1 - cosine distance."""
    col = get_client().get_collection(COLLECTION)
    res = col.query(query_embeddings=embed([query]).tolist(), n_results=top_k)
    return [
        {"id": cid, "score": round(1 - dist, 3), "text": doc, **meta}
        for cid, doc, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        )
    ]