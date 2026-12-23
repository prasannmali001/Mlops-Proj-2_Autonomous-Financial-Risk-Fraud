.PHONY: install lint security test train serve loadtest clean

install:
	pip install --upgrade pip
	pip install -e .

lint:
	ruff check src serving tests
	mypy src serving

security:
	bandit -r src serving -ll

test:
	pytest tests/

train:
	dvc repro

serve:
	uvicorn serving.app:app --host 0.0.0.0 --port 8000 --reload

loadtest:
	locust -f serving/load_testing/locustfile.py --host=http://localhost:8000

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache catboost_info