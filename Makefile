# Paper B --- one-command regeneration of all analysis outputs.
#
#   pip install -r requirements.txt      # radMLBench 1.1, scikit-learn 1.7.2, ... (Python 3.12)
#   make                                 # regenerate every result, figure, and table
#   make test                            # run the leakage + determinism unit tests
#   make study                           # (long, ~days, CPU) re-run the full primary study
#
# `make` (= `make all`) regenerates the summary, statistics, figures, and tables from the
# deposited per-cell results in results/_cells/; it does NOT re-run the multi-day study.

PY := python3

.PHONY: all analyze figures tables test study clean help

all: analyze figures tables            ## regenerate every result, figure and table

analyze:                               ## aggregate per-cell results and recompute all statistics
	$(PY) experiments/aggregate.py
	$(PY) experiments/stats.py
	$(PY) experiments/grid_ablation_stats.py
	$(PY) experiments/reframe_analyses.py

figures: analyze                       ## regenerate all figures
	$(PY) experiments/make_figures.py

tables: analyze                        ## regenerate all tables
	$(PY) experiments/make_tables.py

test:                                  ## run the leakage + determinism unit tests
	$(PY) -m pytest experiments/test_no_leakage.py

study:                                 ## (long, ~days, CPU) re-run the full primary study + ablation
	$(PY) experiments/run_study.py --main-only
	$(PY) experiments/run_grid_ablation.py

help:                                  ## list targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  make %-9s %s\n", $$1, $$2}'
