IMAGE ?= yubi-mm:latest
REPORTS ?= $(CURDIR)/reports

.PHONY: run build test bench calibrate local-run local-test serve clean

## One command: build the pinned image, run all tests, run the end-to-end evaluation.
run: build
	mkdir -p $(REPORTS)
	docker run --rm -v "$(REPORTS):/app/reports" $(IMAGE)

build:
	docker build -t $(IMAGE) .

test: build
	docker run --rm $(IMAGE) uv run --frozen pytest -q

## Full-size benchmark (20 holdout seeds x 8 scenarios + 30 unseen worlds).
bench: build
	mkdir -p $(REPORTS)
	docker run --rm -v "$(REPORTS):/app/reports" $(IMAGE) uv run --frozen mm run

calibrate: build
	docker run --rm $(IMAGE) uv run --frozen mm calibrate

## Without Docker (needs uv: https://docs.astral.sh/uv/)
local-test:
	uv run --frozen pytest -q

local-run:
	uv run --frozen pytest -q && uv run --frozen mm run --seeds 8 --random-worlds 16 --tour-seeds 3

serve:
	uv run --frozen mm serve

clean:
	rm -rf reports .pytest_cache .hypothesis
