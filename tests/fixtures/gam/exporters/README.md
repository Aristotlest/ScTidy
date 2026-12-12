# GAM reference exporters

All fitted numbers come from `gam_cs_refit.R`, run with the reference R/mgcv
(`Rscript --vanilla`; the current references are R 4.6.2 / mgcv 1.9-5, the
`rscript` of `tests/local_paths.toml` / `SCTIDY_RSCRIPT`, regenerated 2026-11-30); inputs reach R as raw little-endian float64 and are
echo-checked bit for bit.

- `export_gam_references.py`: regenerates the five `tests/data/gam_*.json`
  full-fit references (see its docstring for the original settings).
- `regen_k_range_reference.py`: regenerates
  `run-20261112-k-range/oracle/reference.csv` from `input.csv`/`grid.csv`
  parsed with `float_precision='round_trip'`, with the mgcv call of the
  archived k-range `reference.R` (`s(x, bs = "cs", k = k)`, REML, default
  control). Unlike that script's `read.csv` path, the x values are the exact
  float64 values stored in `gam_high_k_r_reference.json`.

```
# from the repository root
python -B tests/fixtures/gam/exporters/regen_k_range_reference.py --rscript RSCRIPT --work DIR \
    --out tests/fixtures/gam/run-20261112-k-range/oracle/reference.csv
```

The two other mgcv references are regenerated with their archived drivers,
each with the same Rscript:

- `tests/data/gam_cs_native_r_reference.json`:
  `internal/docs-history/docs/validation/gam/reproduce_native_reml.py --output DIR
  --rscript WRAPPER` (copy the script to `X/a/b/c/gam/` and link
  `sctidy/_r/gam_cs.py` to `X/a/_gam_cs.py`, since it resolves the repository root
  as `parents[3]`; `WRAPPER` runs `Rscript --vanilla "$@"`; `PYTHONPATH` set to the
  repository root); copy `DIR/native-reml-reference.json`.
- `tests/fixtures/gam/run-20261112-weighted-isolation/reference.csv`:
  `Rscript --vanilla docs/validation/gam/run-20261112-weighted-isolation/reference.R DIR`
  with that run's `input.csv` and `grid.csv` copied into `DIR`; copy `DIR/reference.csv`.
