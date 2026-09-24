.PHONY: dev api web test build-web

dev: ## Start backend + UI together (Ctrl+C stops both)
	trap 'kill 0' INT TERM; \
	PYTHONPATH=src uv run uvicorn research_agent.api.app:app --host 127.0.0.1 --port 8000 & \
	for i in $$(seq 1 60); do \
		curl -sf http://127.0.0.1:8000/docs >/dev/null 2>&1 && break; \
		sleep 1; \
	done; \
	(cd web && npm run dev) & \
	wait

api: ## Backend only (http://127.0.0.1:8000, docs at /docs)
	PYTHONPATH=src uv run uvicorn research_agent.api.app:app --reload --host 127.0.0.1 --port 8000

web: ## Frontend only (http://localhost:3000)
	cd web && npm run dev

test: ## Backend test suite
	PYTHONPATH=src uv run pytest tests/

build-web: ## Production build of the Next.js UI
	cd web && npm run build
