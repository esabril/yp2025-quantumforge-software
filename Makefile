parse-data:
	. .venv/bin/activate
	python scripts/parser.py

create-knowledge-base:
	. .venv/bin/activate
	python scripts/create_knowledge_base.py
