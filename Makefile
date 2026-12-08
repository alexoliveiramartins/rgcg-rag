PY   ?= .venv/bin/python
PORT ?= 8000

.PHONY: local remote

# Qdrant no Docker. Ignora as credenciais do Cloud que estiverem no .env
# (variável definida aqui tem prioridade sobre o .env no load_dotenv).
local:
	docker compose up -d --wait
	QDRANT_URL=http://localhost:6333 QDRANT_API_KEY= $(PY) -m uvicorn src.api:app --port $(PORT)

# Qdrant Cloud, usando QDRANT_URL e QDRANT_API_KEY do .env
remote:
	$(PY) -m uvicorn src.api:app --port $(PORT)
