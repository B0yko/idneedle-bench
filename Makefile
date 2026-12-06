.PHONY: report results check

report:
	uv run --locked python tools/report.py

results:
	uv run --locked python tools/build_data.py
	uv run --locked --extra models python -m idneedle_bench.encode
	$(MAKE) report

check:
	uv run --locked ruff check .
	uv run --locked pytest -q
	uv run --locked python tools/report.py --check
