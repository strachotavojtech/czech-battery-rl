.PHONY: install lint test data train evaluate all smoke

install:
	pip install -e ".[dev]"

lint:
	ruff check . && ruff format --check .

test:
	pytest

data:            ## download real CZ day-ahead prices (about 4 minutes, rate-limited API)
	battery-rl download

train:
	battery-rl train
	battery-rl imitate

evaluate:
	battery-rl evaluate

all: data train evaluate

smoke:           ## whole pipeline on synthetic prices, nothing downloaded
	battery-rl synth
	battery-rl --data data/synthetic.csv train --seeds 0 --run-dir runs/smoke
	battery-rl --data data/synthetic.csv imitate --seeds 0 --run-dir runs/smoke
	battery-rl --data data/synthetic.csv evaluate --run-dir runs/smoke --out results/smoke
