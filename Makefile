IMAGE_NAME ?= yubi-problem2
IMAGE_TAG ?= latest
DOCKER_RUN_FLAGS ?= --rm --network none

.PHONY: build run test clean

build:
	docker build -t $(IMAGE_NAME):$(IMAGE_TAG) .

run: build
	docker run $(DOCKER_RUN_FLAGS) $(IMAGE_NAME):$(IMAGE_TAG)

test: build
	docker run $(DOCKER_RUN_FLAGS) $(IMAGE_NAME):$(IMAGE_TAG) pytest -q

clean:
	rm -rf outputs .pytest_cache .hypothesis
