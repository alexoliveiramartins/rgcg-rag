import os
import sys

from dotenv import load_dotenv
load_dotenv()

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer
from fastembed import SparseTextEmbedding
from langchain.tools import tool

COLLECTION = "rgcg"

bm25 = SparseTextEmbedding("Qdrant/bm25", language="portuguese")
modelo = SentenceTransformer("intfloat/multilingual-e5-small")
client = QdrantClient(
    url=os.environ.get("QDRANT_URL") or "http://localhost:6333",
    api_key=os.environ.get("QDRANT_API_KEY") or None,
)

def formatar(pontos) -> str:
    blocos = []
    for p in pontos:
        pl = p.payload
        cabecalho = " | ".join(filter(None, [
            ", ".join(pl.get("artigos", [])),
            pl.get("capitulo"),
            pl.get("secao"),
        ]))
        blocos.append(f"[{cabecalho}]\n{pl['texto']}")
    return "\n\n---\n\n".join(blocos)


@tool
def buscar(pergunta: str, k: int = 5):
    "Busca chunks do RGCG (Regimento Geral dos cursos de graduação) no Qdrant via busca híbrida."
    dense = modelo.encode("query: " + pergunta, normalize_embeddings=True)
    sparse = next(bm25.query_embed(pergunta))

    pontos = client.query_points(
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

    return formatar(pontos)


@tool
def buscar_artigo(numero: int):
    "Retorna o texto integral de um artigo do RGCG pelo número (ex.: 87). Use para seguir remissões como 'observado o disposto no art. 87'."
    pontos, _ = client.scroll(
        COLLECTION,
        scroll_filter=models.Filter(must=[models.FieldCondition(
            key="artigos", match=models.MatchAny(any=[f"Art. {numero}", f"Art. {numero}º"]),
        )]),
        limit=10,
    )
    return formatar(pontos) or f"Art. {numero} não encontrado."


if __name__ == "__main__":
    pergunta = " ".join(sys.argv[1:]) or input("Pergunta: ")
    print(buscar.invoke({"pergunta": pergunta}))
