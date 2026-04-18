parse-data:
	. .venv/bin/activate &&	python scripts/parser.py

create-knowledge-base:
	. .venv/bin/activate &&	python scripts/create_knowledge_base.py

create-vector-index:
	rm -rf chroma_db
	. .venv/bin/activate &&	pip install -r requirements.txt && python main.py build

index-fast-check:
	. .venv/bin/activate &&	python main.py search "Зачем нужен билдер?" --limit 1

run-bot-verbose:
	. .venv/bin/activate &&	python -m src.secure_rag_pipeline repl --execute-openai-call --verbose

run-bot:
	. .venv/bin/activate &&	python -m src.secure_rag_pipeline repl --execute-openai-call

start:
	docker compose build
	docker compose --profile setup run --rm model-cache
	docker compose --profile setup run --rm indexer
	docker compose run --rm bot
