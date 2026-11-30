# Results guide (poster and report)

Tables and figure values are computed from the files in `results/main` and `results/disjoint` by `src/poster_assets.py`; dataset description, settings and the Liu et al. values are stated text. Figures with titles are in `results/poster` (PDF and PNG).

## Research question
Does learned temporal modeling improve sleep staging beyond label-based smoothing, and how do benefits and failures differ at transitions, for N1, and across age?

## Data and setup
- Sleep-EDF Expanded, sleep-cassette: 153 recordings, 78 subjects (75 with two nights, 3 with one), ages 25–101; single Fpz-Cz channel, 100 Hz, 30-s epochs.
- Preprocessing: S3+S4 merged to N3; movement/unscored epochs removed; wake trimmed to 30 min around sleep; sequences never cross removed gaps or recordings.
- 195,469 epochs: W 65,941 (33.7%), N1 21,522 (11.0%), N2 69,132 (35.4%), N3 13,039 (6.7%), REM 25,835 (13.2%). Six subjects have no N3.
- 10-fold subject-wise CV (both nights together), about 63/7/8 train/validation/test subjects. Early stopping on validation macro-F1.
- CNN: TinySleepNet-style, trained once per fold then frozen (Adam, lr 1e-4, batch 128, unweighted cross-entropy). Heads: BiLSTM and 1-layer Transformer (width 128, 4 heads), AdamW lr 3e-4, 3 seeds, L = 1, 3, 5, 11, 21.
- HMM: Viterbi, transition matrix from training labels, emissions = softmax / class prior. It uses softmax scores over the whole night, not just labels.
- Compute: RTX 2080 Ti; CNN 10.5 min per fold, heads 126 s each, 28 GPU-hours total, peak 2.8 GB.

## Table 1. Main results (pooled, 78 subjects; learned models L = 11, mean of 3 seeds)
| Method | Acc | Kappa | Macro-F1 | 95% CI | F1 W | F1 N1 | F1 N2 | F1 N3 | F1 REM | Mean subject macro-F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| Epoch CNN | 0.796 | 0.717 | **0.727** | 0.709–0.742 | 0.913 | 0.377 | 0.837 | 0.804 | 0.704 | 0.680 |
| Majority vote (3) | 0.804 | 0.728 | **0.730** | 0.711–0.747 | 0.917 | 0.374 | 0.840 | 0.781 | 0.740 | 0.677 |
| Majority vote (5) | 0.805 | 0.729 | **0.729** | 0.709–0.747 | 0.915 | 0.362 | 0.839 | 0.774 | 0.756 | 0.671 |
| Majority vote (9) | 0.802 | 0.724 | **0.723** | 0.703–0.741 | 0.913 | 0.336 | 0.833 | 0.769 | 0.766 | 0.663 |
| HMM (proposal) | 0.784 | 0.711 | **0.744** | 0.722–0.762 | 0.913 | 0.461 | 0.796 | 0.768 | 0.783 | 0.697 |
| HMM (strong) | 0.801 | 0.729 | **0.749** | 0.729–0.767 | 0.917 | 0.449 | 0.821 | 0.781 | 0.779 | 0.699 |
| Random Transformer | 0.815 | 0.745 | **0.757** | 0.738–0.773 | 0.921 | 0.450 | 0.843 | 0.790 | 0.783 | 0.714 |
| Transformer (CNN probabilities) | 0.823 | 0.756 | **0.771** | 0.753–0.786 | 0.925 | 0.491 | 0.846 | 0.797 | 0.794 | 0.723 |
| BiLSTM (CNN probabilities) | 0.817 | 0.749 | **0.768** | 0.750–0.784 | 0.926 | 0.491 | 0.838 | 0.794 | 0.791 | 0.719 |
| Transformer (EEG features) | 0.826 | 0.760 | **0.772** | 0.752–0.788 | 0.925 | 0.489 | 0.850 | 0.794 | 0.800 | 0.732 |
| BiLSTM (EEG features) | 0.829 | 0.764 | **0.775** | 0.755–0.791 | 0.926 | 0.492 | 0.851 | 0.797 | 0.807 | 0.736 |
| Transformer + HMM | 0.801 | 0.732 | **0.761** | 0.739–0.779 | 0.917 | 0.500 | 0.813 | 0.762 | 0.811 | 0.720 |
| BiLSTM + HMM | 0.806 | 0.738 | **0.764** | 0.743–0.781 | 0.919 | 0.501 | 0.819 | 0.765 | 0.814 | 0.722 |

## Table 2. Context length (pooled macro-F1)
| Model | L=1 | L=3 | L=5 | L=11 | L=21 |
|---|---|---|---|---|---|
| BiLSTM, features | 0.727 | 0.757 | 0.766 | 0.775 | 0.779 |
| BiLSTM, probabilities | 0.724 | 0.753 | 0.762 | 0.768 | 0.771 |
| Transformer, features | 0.728 | 0.756 | 0.764 | 0.772 | 0.773 |
| Transformer, probabilities | 0.727 | 0.753 | 0.762 | 0.771 | 0.771 |
| Random Transformer | 0.722 | 0.750 | 0.755 | 0.757 | 0.755 |

## Table 3. Primary paired comparisons (Holm-corrected Wilcoxon on per-subject macro-F1; CI is a subject bootstrap of the pooled difference)
| Comparison | Pooled macro-F1 diff | 95% CI | Subjects better | Holm p |
|---|---|---|---|---|
| HMM (proposal) vs Epoch CNN | +0.017 | +0.008 to +0.027 | 50/78 | 0.004 |
| BiLSTM (EEG features) vs Epoch CNN | +0.048 | +0.042 to +0.054 | 76/78 | <0.001 |
| Transformer (EEG features) vs Epoch CNN | +0.045 | +0.038 to +0.051 | 74/78 | <0.001 |
| BiLSTM (EEG features) vs HMM (proposal) | +0.031 | +0.022 to +0.039 | 64/78 | <0.001 |
| Transformer (EEG features) vs HMM (proposal) | +0.028 | +0.018 to +0.037 | 57/78 | <0.001 |
| BiLSTM (EEG features) vs BiLSTM, L = 1 (no context) | +0.048 | +0.043 to +0.052 | 76/78 | <0.001 |
| Transformer (EEG features) vs Transformer, L = 1 (no context) | +0.044 | +0.039 to +0.048 | 76/78 | <0.001 |
| BiLSTM (EEG features) vs BiLSTM (CNN probabilities) | +0.006 | +0.001 to +0.012 | 58/78 | <0.001 |
| Transformer (EEG features) vs Transformer (CNN probabilities) | +0.001 | -0.004 to +0.006 | 47/78 | 0.019 |
| Transformer (EEG features) vs Random Transformer | +0.014 | +0.011 to +0.018 | 67/78 | <0.001 |
| Random Transformer vs HMM (proposal) | +0.013 | +0.004 to +0.022 | 49/78 | 0.004 |

Against the strong HMM (exploratory): BiLSTM (EEG features) +0.025 (+0.018 to +0.032, Holm p <0.001); Transformer (EEG features) +0.022 (+0.015 to +0.030, Holm p <0.001).

## Table 4. Share of the learned gain recovered by the HMM
| Learned model | Smoother | Fraction | 95% CI |
|---|---|---|---|
| BiLSTM (EEG features) | HMM (proposal) | 0.36 | 0.18–0.54 |
| BiLSTM (EEG features) | HMM (strong) | 0.47 | 0.34–0.60 |
| Transformer (EEG features) | HMM (proposal) | 0.38 | 0.18–0.58 |
| Transformer (EEG features) | HMM (strong) | 0.50 | 0.36–0.65 |

## Table 5. Feature input minus probability input (L = 11): depends on the protocol
| Model | Main run | 95% CI | Disjoint-subject run (1 seed) | 95% CI |
|---|---|---|---|---|
| BiLSTM | +0.006 | +0.001 to +0.012 | +0.027 | +0.018 to +0.035 |
| Transformer | +0.001 | -0.004 to +0.006 | +0.022 | +0.015 to +0.030 |

Disjoint run (CNN and heads trained on different subjects) macro-F1: Epoch CNN 0.711, HMM (proposal) 0.732, HMM (strong) 0.737, Transformer (EEG features) 0.766, BiLSTM (EEG features) 0.767.

## Table 6. Transitions and short bouts
| Method | Err d=0 | Err d=1 | Err d=2–4 | Err d=5+ | Recall bouts 1–3 (class-averaged) | Recall bouts 1–3 (plain) | Short wake bouts detected | Pred. transitions/h (true 12.25 pooled) |
|---|---|---|---|---|---|---|---|---|
| Epoch CNN | 0.407 | 0.333 | 0.258 | 0.107 | 0.564 | 0.538 | 0.715 | 24.0 |
| Majority vote (3) | 0.473 | 0.304 | 0.230 | 0.085 | 0.476 | 0.446 | 0.544 | 11.4 |
| Majority vote (5) | 0.496 | 0.325 | 0.216 | 0.078 | 0.417 | 0.387 | 0.373 | 7.4 |
| Majority vote (9) | 0.516 | 0.345 | 0.220 | 0.071 | 0.374 | 0.339 | 0.279 | 4.9 |
| HMM (proposal) | 0.489 | 0.351 | 0.260 | 0.100 | 0.441 | 0.418 | 0.185 | 3.9 |
| HMM (strong) | 0.470 | 0.324 | 0.233 | 0.088 | 0.452 | 0.435 | 0.308 | 5.5 |
| Random Transformer | 0.412 | 0.322 | 0.231 | 0.080 | 0.518 | 0.520 | 0.616 | 15.3 |
| Transformer (CNN probabilities) | 0.423 | 0.299 | 0.208 | 0.075 | 0.491 | 0.504 | 0.510 | 10.9 |
| BiLSTM (CNN probabilities) | 0.425 | 0.299 | 0.215 | 0.081 | 0.492 | 0.509 | 0.517 | 10.6 |
| Transformer (EEG features) | 0.396 | 0.295 | 0.211 | 0.077 | 0.547 | 0.551 | 0.650 | 13.6 |
| BiLSTM (EEG features) | 0.395 | 0.287 | 0.206 | 0.075 | 0.546 | 0.547 | 0.626 | 12.4 |

Distance 0 = either side of a transition. Predicted-rate test against truth (exploratory, per-subject mean rate, not Holm-corrected): Epoch CNN p <0.001, HMM (proposal) p <0.001, Transformer (EEG features) p <0.001, BiLSTM (EEG features) p 0.407. Per-subject mean true rate is 12.52/h, so do not mix it with the pooled 12.25/h.

## Table 7. Stratified per-subject tests (exploratory; Holm within metric)
| Metric | Comparison | Mean diff | 95% CI | Holm p |
|---|---|---|---|---|
| Error at transition | HMM (proposal) vs Epoch CNN | +0.084 | +0.075 to +0.092 | <0.001 |
| Error at transition | BiLSTM (EEG features) vs Epoch CNN | -0.013 | -0.020 to -0.006 | <0.001 |
| Error at transition | Transformer (EEG features) vs Epoch CNN | -0.012 | -0.018 to -0.005 | 0.002 |
| Error at transition | BiLSTM (EEG features) vs HMM (proposal) | -0.097 | -0.106 to -0.089 | <0.001 |
| Error at transition | Transformer (EEG features) vs HMM (proposal) | -0.095 | -0.104 to -0.087 | <0.001 |
| Error at transition | BiLSTM (EEG features) vs BiLSTM (CNN probabilities) | -0.032 | -0.037 to -0.027 | <0.001 |
| Recall, 1–3 epoch bouts (plain) | HMM (proposal) vs Epoch CNN | -0.123 | -0.137 to -0.109 | <0.001 |
| Recall, 1–3 epoch bouts (plain) | BiLSTM (EEG features) vs Epoch CNN | +0.012 | +0.000 to +0.024 | 0.049 |
| Recall, 1–3 epoch bouts (plain) | Transformer (EEG features) vs Epoch CNN | +0.015 | +0.004 to +0.026 | 0.022 |
| Recall, 1–3 epoch bouts (plain) | BiLSTM (EEG features) vs HMM (proposal) | +0.135 | +0.122 to +0.148 | <0.001 |
| Recall, 1–3 epoch bouts (plain) | Transformer (EEG features) vs HMM (proposal) | +0.138 | +0.125 to +0.152 | <0.001 |
| Recall, 1–3 epoch bouts (plain) | BiLSTM (EEG features) vs BiLSTM (CNN probabilities) | +0.043 | +0.034 to +0.052 | <0.001 |
| Short wake bouts detected | HMM (proposal) vs Epoch CNN | -0.555 | -0.592 to -0.518 | <0.001 |
| Short wake bouts detected | BiLSTM (EEG features) vs Epoch CNN | -0.094 | -0.115 to -0.073 | <0.001 |
| Short wake bouts detected | Transformer (EEG features) vs Epoch CNN | -0.068 | -0.091 to -0.046 | <0.001 |
| Short wake bouts detected | BiLSTM (EEG features) vs HMM (proposal) | +0.461 | +0.427 to +0.495 | <0.001 |
| Short wake bouts detected | Transformer (EEG features) vs HMM (proposal) | +0.486 | +0.453 to +0.521 | <0.001 |
| Short wake bouts detected | BiLSTM (EEG features) vs BiLSTM (CNN probabilities) | +0.113 | +0.089 to +0.139 | <0.001 |
| N1 F1 | HMM (proposal) vs Epoch CNN | +0.086 | +0.069 to +0.103 | <0.001 |
| N1 F1 | BiLSTM (EEG features) vs Epoch CNN | +0.131 | +0.113 to +0.150 | <0.001 |
| N1 F1 | Transformer (EEG features) vs Epoch CNN | +0.126 | +0.105 to +0.147 | <0.001 |
| N1 F1 | BiLSTM (EEG features) vs HMM (proposal) | +0.045 | +0.024 to +0.069 | <0.001 |
| N1 F1 | Transformer (EEG features) vs HMM (proposal) | +0.040 | +0.017 to +0.064 | 0.005 |
| N1 F1 | BiLSTM (EEG features) vs BiLSTM (CNN probabilities) | +0.001 | -0.011 to +0.013 | 0.538 |

## Table 8. Age (exploratory)
| Method | younger (25–51, n=28) | middle (52–67, n=24) | older (69–101, n=26) |
|---|---|---|---|
| Epoch CNN | 0.726 | 0.680 | 0.632 |
| HMM (proposal) | 0.740 | 0.702 | 0.645 |
| HMM (strong) | 0.752 | 0.701 | 0.640 |
| Transformer (EEG features) | 0.781 | 0.723 | 0.688 |
| BiLSTM (EEG features) | 0.787 | 0.729 | 0.687 |

Spearman correlation with age: cnn macro-F1 rho=-0.49, p <0.001; hmm minus cnn rho=+0.03, p 0.820; hmm_strong minus cnn rho=-0.09, p 0.456; bilstm (features) minus cnn rho=-0.08, p 0.459; transformer (features) minus cnn rho=+0.01, p 0.926; bilstm (features) minus hmm rho=-0.04, p 0.729; bilstm (features) minus hmm_strong rho=+0.09, p 0.414; transformer (features) minus hmm rho=+0.01, p 0.939.

## Figures and captions
- **[fig1_method](poster/fig1_method.png)**: Overview. A TinySleepNet-style CNN classifies each 30-s epoch, is trained once per fold and frozen; every method starts from its outputs.
- **[fig2_main_result](poster/fig2_main_result.png)**: Pooled macro-F1 over all 195,469 test epochs of 78 subjects (10-fold, subject-wise). Learned models use L = 11 and average 3 seeds. Intervals describe each method alone; compare methods with the paired tests in the table, not by interval overlap. HMM (strong) was designed after seeing disjoint-run test scores.
- **[fig3_context_length](poster/fig3_context_length.png)**: Macro-F1 against context length. Bars: SD over 3 seeds. L = 1 is the no-context control. Features and CNN probabilities perform similarly here (main run); see the feature-vs-probability table for the disjoint run.
- **[fig4_transitions](poster/fig4_transitions.png)**: Error rate near true stage transitions. Distance 0 = an epoch on either side of a transition. On the first epoch of a new stage (offset 0) the learned models are still slightly worse than the CNN (BiLSTM 0.408, CNN 0.387).
- **[fig5_short_stages](poster/fig5_short_stages.png)**: Left: recall averaged over the five stages, by true bout length. Right: predicted against true transition rate.
- **[fig6_awakening_example](poster/fig6_awakening_example.png)**: SC4001, seed 0. Shaded: a true 2-epoch awakening. Chosen as the first match to a fixed rule (CNN and BiLSTM label wake; HMM and majority vote (5) do not), so it illustrates the failure rather than its frequency. CNN and BiLSTM each detect only the first of its two epochs. Rates are in Table 6.
- **[fig7_per_stage](poster/fig7_per_stage.png)**: Pooled F1 per stage.
- **[fig8_age](poster/fig8_age.png)**: Mean per-subject macro-F1 by age tertile (exploratory).
- **[fig9_confusion](poster/fig9_confusion.png)**: Percent of each true stage assigned to each predicted stage.

Full-size untitled figures, all-method confusion matrices and hypnograms: `results/main/figures`.

## Wording to get right
1. Do not say the gain is proven to come from EEG features (Table 5 differs by protocol).
2. Do not say the HMM sees only labels; it uses softmax scores (the proposal says this and should be corrected).
3. Learned models still lose some short awakenings relative to the CNN (Table 6, 7).
4. The strong HMM was designed after disjoint-run test scores were seen, on the same 78 subjects (its settings were chosen on validation subjects). Tables 7–8 are exploratory.
5. Scope: one dataset, one split, one CNN per fold; 3 seeds for heads in the main run, 1 in the disjoint run.
6. Liu et al. (arXiv 2605.09905): the random Transformer recovers about half the trained gain with a frozen self-supervised encoder (Sleep-EDF-20: 67.96 / 72.87 / 77.29 accuracy); with a supervised encoder their frozen random Transformer (79.96) exceeds the fully supervised model (78.74, with positional encoding). Its Section 4.6 shows a qualitative transition hypnogram. The second Liu paper was not read for this guide.

## Reused work to credit
Sleep-EDF Expanded (PhysioNet), TinySleepNet encoder design, MNE, PyTorch, scikit-learn.
