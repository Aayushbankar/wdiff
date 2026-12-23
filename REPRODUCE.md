# Reproducing `wdiff` Audit & Experiments

## Environment
- Hardware used in audit: Intel Core i5-8350U (8 logical CPUs), 7.4 GiB RAM, 8.0 GiB swap, Linux
- Python `3.11.14`, `numpy 2.4.0`, `scipy 1.17.1`, `safetensors 0.7.0`, `gguf 0.17.1`
- Branch: `fix/audit-and-validation`

## 1. Run Full Test Suite & Linting
```bash
uv run pytest tests/ -q
uv run ruff check src/ tests/
uv run ruff format --check src/ tests/
```

## 2. Run Phase C Validating Experiments (Seeds Fixed)
Requires `/mnt/legion/models/SmolLM2-360M-Instruct-Q4_K_M.gguf` (`sha256: 2fa3f013dcdd7b99f9b237717fa0b12d75bbb89984cc1274be1471a465bac9c2`):
```bash
uv run python FINAL_AUDIT/run_phase_c_experiments.py
```
Outputs are written to `FINAL_AUDIT/repro_logs/phase_c_results.json`.

## 3. Reproduce `SmolLM2-360M` Inspection
```bash
uv run wdiff inspect /mnt/legion/models/SmolLM2-360M-Instruct-Q4_K_M.gguf --json > FINAL_AUDIT/repro_logs/smollm2_360m_inspect.json
```

## 4. Regenerate Paper Figures & PDF
```bash
cd docs/seminar_2026_12_27/paper
/mnt/work/projects/wdiff/.venv/bin/python3 generate_figures.py
xelatex -interaction=nonstopmode paper.tex && xelatex -interaction=nonstopmode paper.tex
```
