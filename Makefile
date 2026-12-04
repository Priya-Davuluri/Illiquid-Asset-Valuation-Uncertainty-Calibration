IMAGE_NAME ?= yubi-problem2
IMAGE_TAG ?= latest
UI_IMAGE_NAME ?= yubi-problem2-ui
DOCKER_RUN_FLAGS ?= --rm --network none

.PHONY: build run test ui clean

build:
	docker build -t $(IMAGE_NAME):$(IMAGE_TAG) .

run: build
	docker run $(DOCKER_RUN_FLAGS) $(IMAGE_NAME):$(IMAGE_TAG)

test: build
	docker run $(DOCKER_RUN_FLAGS) $(IMAGE_NAME):$(IMAGE_TAG) pytest -q

ui:
	docker build -f Dockerfile.ui -t $(UI_IMAGE_NAME):$(IMAGE_TAG) .
	docker run --rm -p 8501:8501 $(UI_IMAGE_NAME):$(IMAGE_TAG)

clean:
	rm -rf outputs .pytest_cache .hypothesis
