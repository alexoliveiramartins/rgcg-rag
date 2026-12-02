import sys

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer
from fastembed import SparseTextEmbedding

COLLECTION = "rgcg"

bm25 = SparseTextEmbedding("Qdrant/bm25", language="portuguese")
modelo = SentenceTransformer("intfloat/multilingual-e5-small")
client = QdrantClient("http://localhost:6333")


def buscar(pergunta: str, k: int = 5):
    dense = modelo.encode("query: " + pergunta, normalize_embeddings=True)
    sparse = next(bm25.query_embed(pergunta))

    return client.query_points(
        COLLECTION,
        prefetch=[
            models.Prefetch(query=dense.tolist(), using="dense", limit=k * 4),
            models.Prefetch(
                query=models.SparseVector(indices=sparse.indices.tolist(), values=sparse.values.tolist()),
                using="sparse",
                limit=k * 4,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=k,
    ).points


if __name__ == "__main__":
    pergunta = " ".join(sys.argv[1:]) or input("Pergunta: ")
    for p in buscar(pergunta):
        c = p.payload
        print(f"\n[{p.score:.3f}] artigos: {', '.join(c['artigos'])}")
        print(c["texto_embedding"])
        print("-" * 80)
