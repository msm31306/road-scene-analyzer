# Status (updated by Claude at each milestone)

Last update: 2026-11-26 (Cairo time). Nothing is running.

## Results
- Summary for the report: `docs/results_summary.md` (all tables, data counts, limitations).
- Visual examples: `docs/examples/` (8 panels, rule-based selection, 3 failures/invalid).
- E1: `runs/E1/metrics.md` (final, calibrated lane prior) and `runs/E1_ablation_nearest_center/metrics.md`.
- E2, E3, E4: `runs/E2|E3|E4/metrics.md`. Learning curves: `runs/<run>/curves.png`.

## Use it
```bash
cd "/Users/macstoreeg/cv final project "
.venv/bin/python app.py                 # GUI, fully automatic on upload
.venv/bin/python -m pytest tests -q     # 143 tests
.venv/bin/python main.py exp configs/E1.yaml
```

## Still owned by the team
- Write the report and slides (the brief forbids an LLM producing the whole project); fill the TODO column in `AI_USAGE.md`.
- Optionally replace substitutes: hand-label TuSimple boxes, own sign photos.
