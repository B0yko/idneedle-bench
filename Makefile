.PHONY: report results check

report:
	uv run --locked python tools/report.py

results:
	uv run --locked python tools/build_data.py
	uv run --locked --extra models python -m idneedle_bench.encode
	$(MAKE) report

check:
	uv run --locked --offline ruff check .
	uv run --locked --offline ruff format --check .
	uv run --locked --offline mypy
	uv run --locked --offline pytest -q
	uv run --locked --offline python tools/report.py --check
