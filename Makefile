.PHONY: install lint type test cov check eval serve

install:
	python -m pip install -e ".[dev]"

lint:
	ruff check .

type:
	mypy

test:
	pytest

cov:
	pytest --cov --cov-report=term

check: lint type test

eval:
	teambrain eval
	teambrain eval-search
	teambrain eval-claims

serve:
	teambrain serve
