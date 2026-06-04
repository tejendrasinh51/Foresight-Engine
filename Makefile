.PHONY: install install-dev lint format test train serve docker-build docker-up mlflow-ui clean

install:
	poetry install --with ml,deep-learning

install-dev:
	poetry install --with dev,ml,deep-learning,airflow

lint:
	poetry run ruff check src tests
	poetry run mypy src

format:
	poetry run black src tests
	poetry run ruff check --fix src tests

test:
	poetry run pytest tests/ -v --cov=src --cov-report=term --cov-report=xml

test-unit:
	poetry run pytest tests/unit -v --cov=src

test-integration:
	poetry run pytest tests/integration -v

train:
	poetry run python pipelines/scripts/train.py --config config/production.yaml

evaluate:
	poetry run python pipelines/scripts/evaluate.py --config config/production.yaml

serve:
	poetry run uvicorn src.serving.app:app --host 0.0.0.0 --port 8000 --reload

serve-prod:
	poetry run uvicorn src.serving.app:app --host 0.0.0.0 --port 8000 --workers 4

docker-build:
	docker build -f infra/docker/Dockerfile.api -t ts-forecasting:latest .

docker-up:
	docker-compose -f infra/docker/docker-compose.yml up -d

docker-down:
	docker-compose -f infra/docker/docker-compose.yml down

mlflow-ui:
	mlflow ui --host 0.0.0.0 --port 5000

clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	rm -rf .pytest_cache .mypy_cache .ruff_cache dist mlruns

pre-commit:
	pre-commit install
	pre-commit run --all-files
