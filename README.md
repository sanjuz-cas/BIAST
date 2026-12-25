# BIAST

Bidirectional Analytic Spectral Transform (BIAST) research code. This repository
contains several generations of the implementation; the Phase 3 runner is the
source of the tabular results used in the current publication revision.

## Phase 3 method used in the current study

The executed implementation is `biast_ieee_phase3_gpu_runner.py`. It performs
training-fitted tabular preprocessing, covariance/dual-Gram eigendecomposition
with a 95% retained-energy rule, a square seeded QR rotation, and a sequential
ReLU encoder / ridge-decoder reconstruction stack. Later encoders are tied to
the preceding decoder transpose. Full features concatenate each layer's
activation and reconstruction. The depth rule checks relative change in raw
reconstruction SSE after at least two layers and stops at a 0.01 threshold or
the 20-layer cap. A ridge readout is either fixed at 0.01 or selected by exact
training LOO conditional on the already constructed feature matrix.

The Phase 3 implementation differs from the older manuscript and legacy
modules: it does not use randomized truncated SVD, a 128-coordinate reduced
projection, or an orthonormal initial encoder. The square QR step preserves the
retained spectral dimension. The tied stack is not a pair of independently
trained reciprocal networks. Do not combine results across implementation
generations without an explicit protocol match.

## Files

- `biast_ieee_phase3_gpu_runner.py`: executed Phase 3 benchmark runner and
  architecture comparators.
- `biast_ieee_gpu_runner.py`: earlier runner; not the Phase 3 source of truth.
- `biast_gpu.py` and `biast_model_loo.py`: legacy NumPy implementations.
- `run_study.py`: earlier fixed-vs-LOO study driver.
- `make_publication_figures.py`: exports vector PDF and 600-dpi PNG figures
  from the cleaned Phase 3 result tables. Requires pandas, matplotlib, numpy,
  and scipy.
- `experiments_to_run.py`: writes a staged experiment plan. It does not
  download data or start jobs. Run `python experiments_to_run.py --output
  BIAST_Research_Experiment_Plan.md`.

## Reproducing figures

The experiment CSVs are not stored in this repository. Use the archived
`phase3_clean_results.csv` and `depth_selection_by_dataset.csv` from the
research artifact package:

```bash
python make_publication_figures.py \
  --results /path/to/phase3_clean_results.csv \
  --depth /path/to/depth_selection_by_dataset.csv \
  --output paper/figures
```

The script writes `biast_phase3_pipeline.pdf`,
`paired_accuracy_differences.pdf`, and `depth_selection_regret.pdf` (plus PNG
previews). Add `--components /path/to/component_factorial_statistics.csv` to
also export the component-effect plot. Use the PDF figures in LaTeX.

## Evidence and limitations

The current benchmark has eight tabular datasets and ten seed-indexed runs per
dataset. On seven CSV tasks, each seed changes both the stratified split and
randomized model features; the official HAR test partition is shared across
its ten model seeds. BIAST's 95.02%
equal-dataset mean accuracy is below RVFL (95.60%) and the tested deep RVFL
architecture comparator (95.41%). The experiments support a competitive,
implementation-specific empirical account, not general superiority. The
training-LOO readout is conditional on a fixed representation, the depth study
covers four datasets, the component factorial covers four datasets, and there
is no faithful matched Bi-PIL reproduction. Details and raw result provenance
are documented in the supplied research handoff and revision manuscript.

## Running the Phase 3 benchmark

The runner was authored for a CUDA environment with PyTorch, pandas, NumPy,
SciPy, scikit-learn, and CUDA-enabled dependencies. Set `DATA_DIR` and output
configuration near the top of `biast_ieee_phase3_gpu_runner.py` for the
environment and verify the dataset split and license before running. The
archived run used two NVIDIA Tesla T4 GPUs. The runner and result provenance
are described in the manuscript's reproducibility section.

