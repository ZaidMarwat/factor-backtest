PYTHON ?= python3
.PHONY: test data summary run
test:
	$(PYTHON) -m pytest -q
data:
	$(PYTHON) -m fbt.data download
summary:
	$(PYTHON) -m fbt.data summary
run:
	$(PYTHON) -m fbt.cli run
