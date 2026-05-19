# Deep Sequence Learning with Multi-Task Supervision for Scalable Population Health Monitoring

This repository provides a complete, reproducible Python implementation scaffold for the paper:
**Deep Sequence Learning with Multi-Task Supervision for Scalable Population Health Monitoring**.

It implements the full pipeline:
- cohort assembly and temporal indexing
- heterogeneous feature encoding and representation alignment
- scalable multi-task deep sequence model
- surveillance-oriented training with forward-chaining evaluation
- metrics: AUROC, AUPRC, C-index, time-dependent AUROC (simple horizon-based)
- subgroup stability evaluation
- scalability benchmarking

The code is designed to run on:
- real datasets (UK Biobank-like longitudinal cohort, NHANES-like survey data), **or**
- a built-in synthetic dataset for end-to-end execution without private data.

> Note: UK Biobank and NHANES data are not included. You must supply your own processed extracts and mapping tables.

---

## 1. Setup

### Create environment
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## 2. Quick start with synthetic data

This runs the full pipeline (preprocess → train → evaluate → benchmark) using generated data.

```bash
python scripts/preprocess.py --config configs/synth.yaml
python scripts/train.py --config configs/synth.yaml
python scripts/evaluate.py --config configs/synth.yaml --ckpt results/synth/best.pt
python scripts/benchmark.py --config configs/synth.yaml --ckpt results/synth/best.pt
```

Outputs are written to:
- `data_processed/`
- `results/<run_name>/`
- `results/<run_name>/tables/` (CSV ready for LaTeX)
- `results/<run_name>/figures/` (plots)

---

## 3. Using real data

### 3.1 Expected raw format (long event table)

Place your raw files under `data_raw/<dataset_name>/` and implement the dataset adapter in:
- `src/data/adapters.py`

The minimal long-format schema used by the preprocessing stage is:

| column | meaning |
|---|---|
| person_id | unique individual id |
| tau0 | baseline time (timestamp or numeric) |
| tau | observation time |
| cont_* | continuous columns (optional wide format) |
| cat_* | categorical columns (optional wide format) |
| codes | list-like codes for interval (ICD, etc.) |
| outcome_time_* | event times per task (optional) |
| outcome_* | binary labels per task (optional) |

If your data are in multiple tables (labs, diagnoses, surveys), use `src/data/adapters.py` to join/align them.

### 3.2 Configure dataset
Edit or copy:
- `configs/ukb.yaml`
- `configs/nhanes.yaml`

Key parameters:
- `delta_days` (surveillance interval length)
- `horizons_days`
- `tasks`
- `splits` (forward-chaining cutoffs)
- feature lists and vocab settings

---

## 4. Model

The default model is a **Transformer encoder** with:
- heterogeneous embeddings: continuous projection, categorical embeddings, code embedding bag
- positional embeddings for time index
- multi-task heads producing logits per task per time interval

See:
- `src/models/model.py`

---

## 5. Evaluation

Evaluation follows a **prospective temporal split** and supports:
- population-level metrics (AUROC, AUPRC)
- survival-style concordance (C-index) using risk scores
- time-dependent AUROC (by horizon; pragmatic implementation)
- subgroup metrics

See:
- `src/eval/metrics.py`
- `src/eval/evaluator.py`

---

## 6. Reproducibility

- Set seeds in config (`seed`)
- Three-run reporting supported via `--runs 3` in `train.py`
- The proposed method outputs mean ± std across runs
- Baselines are supported via `src/baselines/` (templates included)

---

## 7. Citation

If you use this code, please cite your paper.

---

## License
MIT
