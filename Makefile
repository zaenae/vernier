# rebuild every table and figure from the saved answers, needs the data from `make data`
MODEL ?= 0.5b
SPLIT ?= test

tables:
	python -m experiments.rq1 --model $(MODEL) --split $(SPLIT)
	python -m experiments.rq3 --model $(MODEL) --split $(SPLIT)
	python -m experiments.main_tests --model $(MODEL) --split $(SPLIT)
	python -m experiments.errors --model $(MODEL) --split $(SPLIT)
	python -m experiments.checks --model $(MODEL) --split $(SPLIT)
	python -m experiments.figures --model $(MODEL) --split $(SPLIT)

data:
	python -m experiments.data

.PHONY: tables data
