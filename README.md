# rgcg-rag

RAG para tirar dúvidas sobre o RGCG (Regimento Geral dos Cursos de Graduação) da UFG. Você pergunta, ele busca os artigos no Qdrant e o LLM da Maritaca responde citando os artigos.

## Como funciona

- **Indexação** (uma vez só): o docling lê o PDF, o texto é dividido em chunks por Título/Capítulo/Seção, e cada chunk vira um vetor denso (`multilingual-e5-small`) e um esparso (BM25), que vão para o Qdrant.
- **Pergunta**: um agente (LangChain) chama as ferramentas de busca, que fazem busca híbrida (denso + BM25, fundidos com RRF). Se um artigo citar outro ("observado o disposto no art. X"), o agente busca esse artigo direto pelo número.

## Estrutura

```
docs/rgcg.pdf           # o regimento
src/parser.py           # PDF -> markdown (docling) -> chunks
src/indexer.py          # gera os embeddings e envia para o Qdrant (apaga e recria a coleção)
src/query.py            # ferramentas de busca: buscar (híbrida) e buscar_artigo (por número)
src/llm.py              # agente + system prompt
src/api.py              # FastAPI: / (front), POST /pergunta, GET /health
front.html              # front simples
requirements.txt        # só o que a API precisa
requirements-index.txt  # API + docling/easyocr para indexar
```

## Rodando

- Crie o venv e instale as dependências:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

- Copie o `.env.example` para `.env` e preencha:

```bash
cp .env.example .env
```

| Variável | O que é |
|---|---|
| `MARITACA_API_KEY` | chave da API da Maritaca (obrigatória) |
| `QDRANT_URL` | URL do cluster no Qdrant Cloud (ex.: `https://xxxx.cloud.qdrant.io:6333`). Vazia = `http://localhost:6333` |
| `QDRANT_API_KEY` | chave do cluster no Qdrant Cloud. Vazia se for local |

- Suba a API:

```bash
make remote   # usa o Qdrant Cloud (QDRANT_URL e QDRANT_API_KEY do .env)
make local    # sobe o Qdrant no Docker e usa ele, ignorando as credenciais do Cloud
```

Para mudar a porta: `make local PORT=9000`. Sem make, o equivalente ao `remote` é `uvicorn src.api:app --port 8000`.

- Front: `http://localhost:8000/`
- Swagger: `http://localhost:8000/docs`
- Ou direto pelo terminal:

```bash
curl -X POST localhost:8000/pergunta -H 'Content-Type: application/json' -d '{"pergunta":"Quantas faltas posso ter?"}'
```

- Para testar sem a API:

```bash
python -m src.query "frequência mínima"   # só a busca
python -m src.llm                         # agente com uma pergunta de exemplo
```

Roda só com CPU. O processo usa cerca de 2 GB de RAM, e o embedding de cada pergunta leva milissegundos; quem demora é o LLM.

## Qdrant

### Cloud

Se o cluster já estiver indexado, basta preencher `QDRANT_URL` e `QDRANT_API_KEY` no `.env` e rodar `make remote`. Não precisa rodar o indexer.

> O Qdrant Cloud pode suspender clusters gratuitos que ficam parados. Antes de apresentar, confira no painel.

### Local (Docker)

O `make local` já sobe o container e aponta a API para ele, sem precisar mexer no `.env`. Para subir só o Qdrant:

```bash
docker compose up --build -d
```

- A API do Qdrant fica em `http://localhost:6333/`
- Dashboard: `http://localhost:6333/dashboard`

## Indexando

Só é necessário se o banco estiver vazio ou se o PDF mudar. É pesado (o docling faz layout, OCR e fórmulas), então é melhor rodar num PC bom.

```bash
pip install -r requirements-index.txt
python -m src.indexer
```

O indexer usa o Qdrant configurado no `.env` (Cloud ou local). Para indexar no Docker com credenciais do Cloud no `.env`: `QDRANT_URL=http://localhost:6333 QDRANT_API_KEY= python -m src.indexer`. **Cuidado: ele apaga a coleção `rgcg` e a recria do zero.**

## Mostrando para alguém de fora

```bash
cloudflared tunnel --url http://localhost:8000
```

Gera uma URL temporária `https://*.trycloudflare.com` (muda a cada execução). O front usa caminho relativo, então funciona direto pelo túnel.
