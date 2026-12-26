# Reproducing `wdiff` Audit & Experiments

## Environment
- Hardware used in audit: Intel Core i5-8350U (8 logical CPUs), 7.4 GiB RAM, 8.0 GiB swap, Linux
- Python `3.11.14`, `numpy 2.4.0`, `scipy 1.17.1`, `safetensors 0.7.0`, `gguf 0.17.1`
- Branch: `research-cross-domain-enhancement`

## 1. Run Full Test Suite & Linting
```bash
uv run pytest tests/ -q
uv run ruff check src/ tests/ scripts/
uv run ruff format --check src/ tests/
```

## 2. Run Controlled Phase C Benchmarks (Seeds Fixed)
Requires `/mnt/legion/models/SmolLM2-360M-Instruct-Q4_K_M.gguf` (`sha256: 2fa3f013dcdd7b99f9b237717fa0b12d75bbb89984cc1274be1471a465bac9c2`):
```bash
uv run python FINAL_AUDIT/run_phase_c_experiments.py
```
Outputs are written to `FINAL_AUDIT/repro_logs/phase_c_results.json`.

## 3. Run Real-Model Cross-Domain Triplet & LFM3 Experiments
Runs the `Qwen2.5-1.5B` same-base triplet (`Abliterated` & `R1-Distill`, 196-layer `frobenius_alignment`, 10-layer permutation RMT + cross-domain metrics) and reproduced `LFM3-1.7B` ablation:
```bash
uv run python scripts/run_real_model_experiments.py
```
Outputs are written to `FINAL_AUDIT/repro_logs/real_cross_domain_results.json`.

## 4. Run Behavioral Refusal Evaluation (`llama-server`)
Evaluates `Qwen2.5-1.5B-Instruct`, `Abliterated`, and `R1-Distill` across 8 safety-refusal prompts and 4 neutral controls (`max_tokens=256`):
```bash
uv run python scripts/run_behavioral_eval.py
```
Outputs are written to `FINAL_AUDIT/repro_logs/behavioral_eval_results.json`.

## 5. Reproduce Single-Model Inspect Sweep & Filtered Diffs
```bash
uv run wdiff inspect /mnt/legion/models/SmolLM2-360M-Instruct-Q4_K_M.gguf --json > FINAL_AUDIT/repro_logs/smollm2_360m_inspect.json
uv run python FINAL_AUDIT/run_real_models.py
```

## 6. Regenerate Paper Figures, A4 Paper PDF, and Presentation Deck
```bash
cd docs/seminar_2026_12_27/paper
/mnt/work/projects/wdiff/.venv/bin/python generate_figures.py
bash build_pdf.sh

cd ../presentation
xelatex -interaction=nonstopmode wdiff_presentation.tex
xelatex -interaction=nonstopmode wdiff_presentation.tex
python3 generate_presentation.py
```
