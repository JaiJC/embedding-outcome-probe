# embedding-outcome-probe

A small evaluation harness for one question: does a patient-state embedding at time t0 contain information about the future?

You score an embedding by fitting a lightweight head on it and measuring time-window outcomes (death within 12, 24, 36 months) out-of-fold, with censoring handled properly. Real data included: TCGA-LIHC (354 patients, 125 deaths) with clinical, mutation, copy-number and RNA-seq.

    pip install numpy pandas scikit-learn
    python tests/test_metrics.py                  # metric checks (matches sklearn ROC AUC when nothing is censored)
    python run_demo.py                            # ablation + leakage canary, about 1 minute, writes results.json
    python run_demo.py --embeddings my.csv        # score your own embeddings, same protocol

`my.csv`: first column `patient_id` (order and ids in `data/patient_ids.txt`), then one column per embedding dimension. Compute embeddings from baseline data only. Expected output of `run_demo.py` is in `run_output.txt`.

## What it does

- **Patient-level folds, repeated 10x5.** Scaling and PCA are fit on the training fold only.
- **Censoring is handled, not dropped.** Uno IPCW time-dependent AUC and IPCW Brier at each horizon. Patients censored before h are kept in the metric and left out of head training, since their window outcome is unknown.
- **Paired bootstrap** on the difference between two embeddings (same resamples), because n is small.
- **Leakage canary.** The same pipeline on survival labels shuffled across patients must land near 0.5.
- **Fixed head.** L2 logistic regression, C=0.05, not tuned. No hyperparameter search to leak through.

## What the bundled run shows (TCGA-LIHC, see run_output.txt)

1. RNA-seq (10 in-fold PCs) reaches AUC 0.72 at 12 and 24 months. Clinical-only (age, sex, stage, grade) is 0.61 to 0.66. Clinical + RNA adds +0.08 to +0.09 AUC with a paired CI that excludes zero at all three horizons.
2. Concatenating all four modalities does worse than clinical + RNA (0.67 vs 0.70 at 24 months). With n=354, weak modalities cost more than they add. Copy-number and a random-noise embedding both sit at or below 0.5.
3. Selecting the top 10 of 2000 genes on all patients, then cross-validating, scores AUC 0.747 on shuffled labels, the same as on real labels (0.745). Done inside the folds it scores 0.52 and 0.68. A leaky pipeline cannot tell signal from noise.
4. An embedding with no signal can score a little below 0.5 out-of-fold (a known cross-validation effect). Use the noise row as the reference, not 0.5.

## Limits

- This is not a trained patient-state model. It is a harness plus conventional baselines, and the baseline embeddings are plain PCA, so the numbers say how hard the endpoint is, not how good S(t) can get.
- It tests whether the state contains the future. It does not test the intervention-conditioned prediction S(t), A(t) to S(t+1). That needs paired pre and post states with the treatment recorded, which TCGA does not provide.
- Overall survival only, no progression-free endpoints (TCGA has them but they are noisy). No external validation cohort. Median follow-up is 19 months, so the 36-month window is thin (87 patients alive past it).
- Features were chosen by variance or frequency only (no labels). Data: cBioPortal datahub `lihc_tcga`, rebuilt with `prep_data.py` (needs internet).

