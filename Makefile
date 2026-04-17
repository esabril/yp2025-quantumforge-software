parse-data:
	. .venv/bin/activate
	python scripts/parser.py

create-knowledge-base:
	. .venv/bin/activate
	python scripts/create_knowledge_base.py

create-vector-index:
	. .venv/bin/activate
	pip install -r requirements.txt
	python main.py build

index-fast-check:
	. .venv/bin/activate
	python main.py search "Зачем нужен билдер?" --limit 1