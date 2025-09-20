PYTHON ?= python3
.PHONY: test data summary run grid robust
test:
	$(PYTHON) -m pytest -q
data:
	$(PYTHON) -m fbt.data download
summary:
	$(PYTHON) -m fbt.data summary
run:
	$(PYTHON) -m fbt.cli run
grid:
	$(PYTHON) -m fbt.cli grid
robust:
	$(PYTHON) -m fbt.cli robust
