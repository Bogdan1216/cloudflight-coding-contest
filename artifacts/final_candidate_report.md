# Final replay-trained candidate report

**DO NOT DEPLOY: no candidate passed every required gate.**

The local champion and submission remain unchanged. The frozen before-training archive is permanent. No upload was performed.

Current champion: `artifacts\champion_before_replay_training.onnx`; SHA256 `d8e41cf7bfe16dc1b9565a9ba50b3853bd9f3992eb9c2d1eff7bd367bc403817`; 2,861,609 bytes; opset 17; 709,506 trainable parameters (713,700 initializer elements including fixed buffers); validator ACCEPTED.

Best challenger: candidate **C**, `artifacts\replay_training\frozen_candidates\candidate_C_a8886f552db6.onnx`; SHA256 `a8886f552db6c6c795521e0d0b904333c8e851f969e820a9888df5fa52275c81`; 2,861,609 bytes; opset 17. Selection prioritizes passing all discovery/tactical gates, then strongest worst-opponent rate, then direct champion rate. All three fail the majority-of-known-failures tactical gate.

| Candidate | Qualification | CYAN | MAGENTA | Wilson 95% | Fixed failures | Retained wins |
|---|---:|---:|---:|---|---|---|
| A | 117/200 (58.50%) | 62.00% | 55.00% | 51.57%–65.11% | 3/9 | 27/28 |
| B | 223/400 (55.75%) | 58.50% | 53.00% | 50.85%–60.54% | 3/9 | 26/28 |
| C | 120/200 (60.00%) | 58.00% | 62.00% | 53.08%–66.54% | 3/9 | 26/28 |

Independent frozen hold-out for C: **60/100 (60.00%)**, CYAN 62.00%, MAGENTA 58.00%, Wilson 95% 50.20%–69.06%. No training or model tuning followed hold-out exposure.

Descriptive pooled head-to-head: 180/300 (60.00%), CYAN 59.33%, MAGENTA 60.67%, Wilson95 54.36%-65.38%. This does not replace the separate qualification and hold-out gates.

## League payoff matrix

| Model | historical | previous_B | exploiter_C | distinct_rejected | second_adversary | level3 | greedy | Worst |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| champion | 77.50% | 28.75% | 43.75% | 41.25% | 42.50% | 85.00% | 93.75% | 28.75% |
| A | 77.50% | 42.50% | 43.75% | 50.00% | 58.75% | 85.00% | 97.50% | 42.50% |
| B | 88.75% | 42.50% | 47.50% | 61.25% | 60.00% | 88.75% | 95.00% | 42.50% |
| C | 76.25% | 48.75% | 47.50% | 52.50% | 55.00% | 86.25% | 97.50% | 47.50% |

Each league cell contains 80 paired games, 40 per side. Direct qualification and hold-out are separate from these screening estimates. Files and opponent hashes are in the arena manifest; the previous strongest B was archived before reusing the A/B/C filenames.

Worst challenger matchup: **exploiter_C 38/80 (47.50%)**.

## Gate decision

- Discovery gate: True.
- Fresh hold-out gate: True.
- Majority-of-known-failures plus retention gate: False.
- League regression gate: True.

Promotion requires ≥56% overall, ≥52% each side and Wilson lower bound >50% in qualification and hold-out, more than half the original failing tactical fixtures fixed, at least 85% of original successful winning fixtures retained, and no league regression larger than 15 percentage points. A positive small arena is insufficient.

Exact best-candidate final validation: **ACCEPTED**. Final CPU inference means after 20 warm-up / 200 calls: batch1 0.424 ms, batch8 1.177 ms, batch16 1.677 ms. One dynamic FLOAT input [batch,16,8,8], FLOAT policy [batch,4096], FLOAT value [batch], embedded weights, opset17 and accepted operators. Official Windows resource checks are approximate and do not reproduce Linux hard limits.

Search settings: unmodified official MCTS100, c_puct1.5, batch8, virtual_loss1, root alpha0.3/epsilon0.15, opening temperatures1.0/0.5 over first eight actions, adaptive budget disabled. Seeds: training self-play22,000,000–22,000,015; qualification31,000,000–31,000,099; league32,000,000–32,000,039; hold-out33,000,000–33,000,049; qualification extension34,000,000–34,000,099. Role-independent paired RNG streams match the preceding benchmark protocol.

## Interpretation

The new data produces promising full-game results, but every controlled candidate fixes only three of nine original tactical failures and leaves the critical firewall policy-mass test unresolved. This does not meet the requested defensive improvement standard. Aux-task improvements cannot be claimed from one qualification block; paired game rows and the league give the relevant evidence. No architecture-capacity conclusion follows from these experiments.

The next supported experiment is more diverse exact defensive/firewall counterfactual data with teachers checked against the bounded-turn oracle, while retaining the offensive fixtures. The observed failures do not support enlarging the model by default.

Evidence: [replay analysis](tournament_replay_analysis.md), [tactical fixtures](tactical_regression.json), [payoffs](arena_payoff_matrix.csv), and raw files under `replay_training/arenas/`.

## Training hold-out diagnostics

| Model | Policy loss | Policy KL | Value MAE | Value sign | Teacher top1 | Teacher top3 |
|---|---:|---:|---:|---:|---:|---:|
| A | 2.068 | 0.489 | 0.659 | 69.70% | 55.30% | 81.82% |
| B | 2.066 | 0.488 | 0.665 | 70.45% | 55.30% | 81.82% |
| C | 2.067 | 0.489 | 0.666 | 68.18% | 56.06% | 81.06% |

The 132-state hash hold-out contains zero high-confidence Kernel-danger examples; danger calibration cannot be inferred from this split. Exact full-fixture danger checks are reported in `kernel_safety_report.json`, and fresh arenas remain decisive. One exact opening state has conflicting real-game outcomes; original outcomes are preserved in the dataset, while the deduplicated training corpus uses one search-enhanced record. Aggregating outcome targets for such collisions is an identified limitation for the next controlled experiment.

## Opening variance and controlled comparisons

- qualification: 194/200 distinct first-eight-action hashes, largest line 1.50%, paired-seed bootstrap95 52.50%–67.00%.
- holdout: 99/100 distinct first-eight-action hashes, largest line 2.00%, paired-seed bootstrap95 50.00%–70.00%.
- B minus A, common first 200 games: -3.50 percentage points; paired-seed bootstrap95 [-11.50, +4.50] points.
- C minus B, common first 200 games: +5.00 percentage points; paired-seed bootstrap95 [-2.50, +12.50] points.

These intervals resample whole two-game seed pairs. They supplement the requested nominal Wilson intervals and do not establish superiority of an auxiliary task when the interval includes zero.

Completed 3,140 fresh strength-evaluation games, plus 16 training self-play games and the permanent 80-state tactical fixture suite.

DO NOT UPLOAD — CURRENT CHAMPION REMAINS STRONGER
