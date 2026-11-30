# Sleep-stage temporal modeling experiment

This repository contains a runnable implementation of the experiment plan in the project proposal. It compares an epoch-wise CNN with predicted-label smoothing, HMM decoding, and context models that read neighboring CNN features.

## Install and run

Use Python 3.10 or newer. The full cross-validation run is designed for a CUDA GPU; it can run on CPU, but training will take much longer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_experiment.py --download --data-dir data/sleep-edf --output-dir outputs/sleep-edf
```

`--download` uses MNE's PhysioNet helper to fetch the Sleep-EDF sleep-cassette recordings. The dataset contains 78 subjects and 153 nights, so the first run needs an internet connection and several gigabytes of disk space. If you already downloaded the EDF files, put the paired `*-PSG.edf` and `*-Hypnogram.edf` files under one directory and pass that directory to `--data-dir` without `--download`.

To run a smaller pilot before the 10-fold experiment:

```bash
python run_experiment.py --download --subjects 0 1 2 3 --folds 4 \
  --baseline-epochs 2 --context-epochs 1 --no-plots \
  --data-dir data/sleep-edf-pilot --output-dir outputs/pilot
```

Run `python run_experiment.py --help` to see all options. The full default run trains the baseline once in each of 10 subject-wise folds, then fits two temporal models at four context lengths in every fold.

## Procedure implemented

- Load the Fpz-Cz EEG channel, resample to 100 Hz, and divide it into consecutive 30-second epochs. The input is kept in microvolts and divided by 100 for neural-network training. No additional filtering is applied because the proposal does not specify a filter.
- Map wake, N1, N2, N3, and REM to five classes; merge stages 3 and 4 into N3. Trim to 30 minutes before the first scored sleep epoch and after the last one. Exclude movement, unknown, and unscored epochs.
- Split unique subjects into 10 shuffled folds, keeping both nights from a subject in the same fold. Model context and HMM transition counts stop at recording boundaries and at gaps created by excluded epochs.
- Train one TinySleepNet-style convolutional epoch classifier per fold. Freeze it, then cache its features and predictions for all comparisons. Epoch features are cached as float16 to reduce disk use and converted back to float32 for temporal-model training.
- Compare the baseline to majority-vote filters with 3, 5, and 9 epochs; an HMM; a BiLSTM; and a one-layer Transformer. BiLSTM and Transformer context lengths default to 3, 5, 11, and 21 epochs. The CNN encoder is frozen for both temporal models.
- Decode baseline and learned-model probabilities with Viterbi using a transition matrix estimated only from that fold's training labels. Emission scores are each model's softmax probabilities divided by training-fold class priors and normalized. HMM transition counts use additive smoothing `--hmm-alpha` (default 0.1).
- Include a frozen random Transformer on 11-epoch CNN-feature windows. Its weights are initialized randomly and never trained; the fold's trained CNN classification head is reused after the random feature transformation. This makes the random-attention comparison executable without introducing an additional trained head.
- Use fixed-label macro-F1 as the main metric. Report pooled and per-subject accuracy, Cohen's kappa, macro-F1, and per-class F1; compare per-subject scores with paired Wilcoxon signed-rank tests. The HMM gain fraction uses pooled macro-F1.
- Report error by distance to a true stage transition (0, 1, 2-4, and 5+ epochs), where distance 0 is the first epoch carrying the new stage label; macro recall over classes represented in 1-3 epoch bouts; transition counts per hour of retained scored data; N1 F1; and age-group results. Age groups use dataset age tertiles because the proposal does not specify fixed cutoffs.
- Save normalized confusion matrices and a full-night hypnogram for the longest test recording in each fold. Blank spans in hypnograms show epochs removed during preprocessing.

The CNN convolutional stem follows the architecture in the [official TinySleepNet repository](https://github.com/akaraspt/tinysleepnet); this PyTorch implementation and its optimizer schedule are a lightweight reproduction for this experiment, not a drop-in reimplementation of the original training code.

The architecture widths, optimizer settings, number of epochs, context-edge padding, HMM smoothing constant, random-Transformer ablation, and age tertiles make the proposal's unspecified implementation choices concrete. They are recorded in `run_config.json`; change their command-line options where available before comparing results to another implementation.

## Outputs

The output directory contains:

- `pooled_metrics.csv`, `per_subject_metrics.csv`, `paired_wilcoxon.csv`, and `hmm_gain_fraction.csv`
- `transition_distance_errors.csv`, `short_bout_recall.csv`, `transition_rates.csv`, `age_group_metrics.csv`, and `age_group_assignments.csv`
- `predictions.npz`, per-fold prediction archives, `fold_assignments.csv`, and `resource_usage.csv`
- CNN and context-model checkpoints, cached preprocessed signals/features, confusion-matrix CSVs, `confusion_matrices.png`, and per-fold hypnogram plots

The dataset and generated cache can be large. Context features use float16; for the full 10-fold run, keep `--output-dir` on a drive with several gigabytes free.


## Final experiment pipeline (used for the reported results)

The commands above run the original single-process prototype (`run_experiment.py`). The final runs use `src/`:

```bash
bash scripts/download_data.sh                                   # 306 EDF files, SHA-256 verified
python src/prepare.py                                           # outputs/prep (labels cross-checked against a second parser)
python -m pytest tests                                          # Viterbi/posterior vs brute force, gaps, splits, ...
sbatch --array=0-9 scripts/fold.sbatch --protocol main --seeds 3
sbatch --array=0-9 --time=04:00:00 scripts/fold.sbatch --protocol disjoint --seeds 1 --lengths 1 11
sbatch --dependency=afterok:<JOB> scripts/evaluate.sbatch main  # (and: disjoint)  -> results/<protocol>
```

Differences from the prototype: per-fold validation subjects (7) with early stopping on macro-F1; a single-epoch (L=1) control and a softmax-input control for the learned models;
a random-Transformer ablation with a trained linear read-out; 3 seeds per head (main); GPU-resident data; one fold per SLURM task; Holm correction and subject-level bootstrap intervals;
symmetric transition distance; per-subject macro-F1 over the stages present in that subject. `disjoint` trains the CNN and the sequence heads on different subjects, because
in `main` the heads see in-sample CNN features. The HMM in the proposal is `hmm`; `hmm_strong` (decoder, prior exponent and emission scale chosen on validation subjects) was added
after inspecting results of the disjoint run on the test subjects and its grid was widened once afterwards; it is a robustness check.

After `evaluate.sbatch main`, run `sbatch scripts/supplement.sbatch` for per-subject per-class F1, stratified/age tests (exploratory) and the all-method confusion/hypnogram figures.

Results guide with every table, figure, caption and caveat: [results/README.md](results/README.md). Regenerate with `python src/poster_assets.py`; `python src/audit.py` re-checks the results from the raw fold files (needs `outputs/`).
