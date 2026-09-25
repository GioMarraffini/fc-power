.PHONY: table1 table1-compute tables figures check fetch clean-results

# Render Table 1 from the committed per-fold results. No imaging data needed.
table1:
	python scripts/table1.py --render

# Recompute Table 1 from the timeseries. Needs FCPOWER_DATA.
table1-compute:
	python scripts/table1.py --compute --all

# Every table of the paper, from committed results.
tables:
	python scripts/table1.py --render
	python scripts/table_matched.py --render
	python scripts/table_screen.py --render
	python scripts/table_bench.py --render
	python scripts/table_pretrain.py --render
	python scripts/table_grid.py

# Every figure, into figures/out/.
figures:
	for f in figures/make_fig*.py; do python $$f; done

# fig_heat and fig_geo read figures/spectra_dump.npz, which is built from the HCP
# timeseries by figures/dump_spectra.py and is not distributed (HCP data use terms).

# Download the released checkpoints (and, with CORPUS=1, the 26 GB corpus) from Hugging Face.
fetch:
	python scripts/fetch_release.py $(if $(CORPUS),--corpus,)

# Load the released checkpoints.
check:
	python scripts/check_checkpoints.py

clean-results:
	rm -f results/table1_*.json
