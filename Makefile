.PHONY: install test lint train bench bench-quick attack external size clean

install:
	python3 -m pip install -e ".[dev,proxy]"

test:
	python3 -m pytest

lint:
	python3 -m ruff check src bench tests

train:
	python3 -m bench.train --out .llmfw/clf.npz

bench: train
	python3 -m bench.run --split eval --mutations --out results

bench-quick:
	python3 -m bench.run --split eval --out results --no-classifier

attack:
	python3 -m bench.adversarial --out results

external:
	test -n "$(FILE)" || (echo "usage: make external FILE=/path/to/file.jsonl" && exit 1)
	python3 -m bench.external --path "$(FILE)" --out results

size:
	bash scripts/check_size.sh

clean:
	rm -rf .pytest_cache .ruff_cache .llmfw results build dist src/*.egg-info
