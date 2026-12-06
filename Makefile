.PHONY: run test docker-run

test:
	pytest -v

run:
	pytest -v && python -m src.main

docker-run:
	docker build -t yubi-pms . && docker run --rm yubi-pms
