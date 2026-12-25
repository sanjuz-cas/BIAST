#!/usr/bin/env python3
"""Build a staged, reproducible experiment plan for the BIAST paper.

This file writes a Markdown plan. It does not download data or launch jobs.
It uses only the Python standard library and runs in Colab or locally.
"""

from __future__ import annotations

import argparse
from pathlib import Path


CURRENT_DATASETS = 8
TARGET_DATASETS = 20
OUTER_SPLITS = 5
INITIALIZATIONS = 3
DEPTH_STUDY_MIN_DATASETS = 12


def build_plan() -> str:
    extra = TARGET_DATASETS - CURRENT_DATASETS
    biast_fits = TARGET_DATASETS * OUTER_SPLITS * INITIALIZATIONS
    return f"""# BIAST: experiments before submission

This plan separates required evidence from useful extensions. It starts from the current eight-task study. The proposed target is {TARGET_DATASETS} datasets, so the first expansion adds {extra}. Twenty is a practical target, not a universal threshold. More datasets help only when they add meaningful variation and use sound splits.

## Priority 0: make the current evidence auditable

- Freeze the implementation commit, environment, dataset versions, preprocessing, split seeds, and metric code.
- Save row identifiers for every split. Record each dataset's source, license, task type, class count, sample count, feature count, missingness, and categorical share.
- Re-run the existing eight tasks from a clean environment. Confirm that tables and figures match the archived CSVs.
- Reconcile the manuscript's word-count convention with the conference. Its guideline requires at least 5,000 words and at most 12 pages including references. Report both body-only and whole-document counts until the organizers clarify the convention.

## Priority 1: expand the benchmark

Add {extra} datasets to reach {TARGET_DATASETS}. Select them before seeing model results. Cover small and medium sample sizes, binary and multiclass tasks, balanced and imbalanced targets, numeric and mixed features, and a range of difficulty. Prefer established public datasets with clear licenses and stable versions. Avoid near-duplicates and tasks with likely target leakage.

Use five repeated outer splits per dataset and three model initializations per split. Keep each split identical across methods. Preserve group, subject, or time structure when the task requires it. For the existing HAR task, retain the official subject-separated test set and describe its different uncertainty source. This design gives {biast_fits} BIAST fit slots across the target benchmark. Estimate wall time with a pilot before committing to the full grid.

## Priority 2: complete fair baselines

- Keep ELM, RVFL, deep RVFL, and BIAST as the analytic comparison family.
- Add tuned logistic regression and RBF-SVM as compact conventional baselines.
- Add one or two strong tree ensembles, such as CatBoost, LightGBM, or XGBoost, when installation and licenses permit.
- Use the same outer splits and preprocessing rules. Give every tuned method a declared, comparable search budget. Tune only inside the training partition.
- Record training and inference time, peak memory, and failures. Separate preprocessing cost from model fit cost.
- Include one modern tabular neural or foundation baseline only if its compute and tuning budget can be matched and fully recorded. Treat it as an extension if not.

## Priority 3: make depth selection decisive

Run the depth study on at least {DEPTH_STUDY_MIN_DATASETS} datasets, ideally all {TARGET_DATASETS}. Compare fixed depths, the current reconstruction-SSE stopping rule, and a training-only label-based selector. Choose depth inside the training data. Keep the test-oracle depth as a diagnostic only. Report regret, selected depth, accuracy, macro-F1, and balanced accuracy per task.

## Priority 4: strengthen ablations

Repeat the component factorial on at least 12 datasets. Predefine contrasts for spectral compression, QR rotation, reconstruction features, and adaptive stopping. Keep all other settings fixed. Report effect estimates and confidence intervals. A non-significant result is not evidence of equivalence; use an equivalence margin only if it is justified and declared in advance.

## Analysis and reporting

- Pre-register one primary metric. Macro-F1 or balanced accuracy is preferable when class balance varies. Keep accuracy as a secondary metric.
- Treat datasets as the main unit for cross-task claims. Show per-dataset results and paired differences. Use corrected paired tests or a Friedman-family analysis when its assumptions and comparison set fit. Report effect sizes and uncertainty, not only p-values.
- Separate split variation from initialization variation. Do not count repeated seeds on one fixed test set as independent datasets.
- Publish exact configurations, seeds, package versions, hardware, and failure handling. Keep test labels out of model and depth selection.
- State the implementation limits directly. Do not claim general superiority or a matched reproduction without matching code and protocol.

## Execution order

1. Audit and reproduce the current eight-task package.
2. Pilot three new datasets and estimate compute and failure rates.
3. Freeze the dataset list, split protocol, metrics, and tuning budgets.
4. Run the full benchmark and baseline grid.
5. Run depth and component studies.
6. Regenerate all tables and vector figures from saved result files.
7. Recheck the 12-page limit and the conference word-count rule.

## Run accounting

At the target size, BIAST alone uses {TARGET_DATASETS} x {OUTER_SPLITS} x {INITIALIZATIONS} = {biast_fits} fit slots. This is a planning count, not a runtime estimate. Pilot representative small and large tasks first. Do not launch the full grid until data licenses, splits, and output logging are confirmed.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("BIAST_Research_Experiment_Plan.md"),
        help="Markdown output path (default: BIAST_Research_Experiment_Plan.md)",
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(build_plan(), encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
