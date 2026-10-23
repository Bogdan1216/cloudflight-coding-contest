# Promotion decision

The challengers do not qualify for replacement.

No training, architecture changes, upload or submission overwrite was performed during this assessment. Champion v0 remains archived byte-for-byte.

## Direct qualification against champion v0

| Candidate | Wins/games | Overall | CYAN | MAGENTA | Wilson 95% | Gate |
|---|---:|---:|---:|---:|---|---|
| A | 87/200 | 43.50% | 45.00% | 42.00% | 36.82%–50.43% | FAIL |
| B | 227/400 | 56.75% | 65.50% | 48.00% | 51.85%–61.52% | FAIL |
| C | 195/400 | 48.75% | 47.50% | 50.00% | 43.89%–53.64% | FAIL |

Gate: overall ≥56%, each side ≥52%, Wilson lower bound >50%. B and C received 200 additional fresh games each after the initial 200-game samples; A was rejected at 200 because its interval was below the target strength.

B’s overall edge does not overcome its measured MAGENTA regression. The extra games were evaluation only; weights remained frozen.

## Both-side league payoff matrix

Each cell is 80 games, 40 per side, with common paired seeds across model rows. Worst is the minimum observed opponent rate, a conservative pure-strategy worst-case score; 80-game league cells are screening estimates, not proof of ordering.

| Model | Historical | Retained exploiter | Distinct reject | Second adversary | Level 3 | Greedy | Worst |
|---|---:|---:|---:|---:|---:|---:|---:|
| v0 | 78.75% | 42.50% | 51.25% | 36.25% | 90.00% | 98.75% | 36.25% |
| A | 76.25% | 41.25% | 66.25% | 63.75% | 93.75% | 95.00% | 41.25% |
| B | 66.25% | 53.75% | 61.25% | 67.50% | 87.50% | 96.25% | 53.75% |
| C | 71.25% | 42.50% | 56.25% | 56.25% | 85.00% | 95.00% | 42.50% |

Opponent files:

- Historical: `level-3/level4/candidate_0.onnx`.
- Retained exploiter: `artifacts/data_league/exploiter_C.onnx`.
- Distinct reject: `level-3/level4_resnet/calibrated_0_3.onnx`.
- Second adversary: `level-3/level4_resnet/best_challenger.onnx`.
- Level 3: `level-3/level3_baseline.onnx`.
- Greedy: `official colony_one.baselines.GreedyAgent`.

## Untouched final hold-out

Candidate B was selected by the strongest minimum league rate, with direct-v0 rate as tie-breaker. Selection used discovery and league games only. No model tuning followed hold-out exposure.

Fresh hold-out: **59/100 (59.00%)**; CYAN 72.00%; MAGENTA 46.00%; Wilson 95% 49.20%–68.13%. Hold-out gate: FAIL.

For completeness, all candidate B versus v0 games pooled: 286/500 (57.20%), CYAN 66.80%, MAGENTA 47.60%, Wilson 95% 52.82%–61.47%. This pooled number is descriptive; it does not replace the separate qualification and hold-out gates.

## Opening variance and confidence

| Candidate | Unique opening hashes / games | Largest opening share | Paired-seed bootstrap 95% |
|---|---:|---:|---|
| A | 193/200 | 1.50% | 36.00%–51.00% |
| B | 372/400 | 2.00% | 52.00%–61.50% |
| C | 369/400 | 3.00% | 44.00%–53.50% |

Hashes cover the first eight played actions, including team and formatted official action. Four ordered seed-block rates, repeated openings, and per-side confidence intervals are in `promotion/diagnostics.json`. Diversity shows the arenas did not repeat one deterministic opening. It does not establish robustness to all possible openings. Wilson intervals are the requested nominal binomial intervals; the bootstrap resamples whole two-game seed pairs.

## Format and CPU measurements

| Candidate | Bytes | Opset | Official validation | Batch 1 ms | Batch 8 ms | Batch 16 ms |
|---|---:|---:|---|---:|---:|---:|
| A | 2,861,609 | 17 | ACCEPTED | 0.491 | 1.558 | 1.785 |
| B | 2,861,609 | 17 | ACCEPTED | 0.399 | 1.095 | 1.988 |
| C | 2,861,609 | 17 | ACCEPTED | 0.577 | 1.024 | 1.840 |

CPU latency is the mean of 200 calls after 20 warm-up calls, using official OnnxEvaluator and real saved observations. All candidate graphs have one dynamic FLOAT input [batch,16,8,8], FLOAT policy [batch,4096], FLOAT value [batch], embedded weights and accepted operators. Exact signatures and operators are in diagnostics; unabridged validator outputs are in `promotion/{A,B,C}_validation.txt`. The Windows validator reports approximate resource checks; it cannot reproduce Linux hard limits. No limit failure occurred in these local official checks.

## Reproducibility and preserved bytes

Official engine and scene are unchanged. `MCTSConfig(simulations=100)` retains c_puct=1.5, batch_size=8, virtual_loss=1, root Dirichlet alpha=0.3/epsilon=0.15, warm-up temperatures (1.0,0.5) over two four-action blocks, and disabled adaptive simulations. Rules, encoding and legal actions come directly from the official environment.

Seeds: discovery 11,000,000–11,000,099; league 12,000,000–12,000,039; hold-out 13,000,000–13,000,049; B/C extension 14,000,000–14,000,099. These ranges are disjoint from the training and previous arena ranges. Every seed swaps candidate CYAN/MAGENTA with independent role-based RNG streams.

Additional Level 4 CPU probe: 16 fresh games, seeds 15,000,000–15,000,001, MCTS100 with the same defaults. Maximum whole-game process CPU 3.172 s; maximum per-side search CPU 1.609 s. This is observed local headroom, not a bound on every tournament game. Probe outcomes are not used to select the model; details are in `promotion/runtime.json`.

- `champion_v0.onnx`: 2,861,609 bytes; SHA256 `d8e41cf7bfe16dc1b9565a9ba50b3853bd9f3992eb9c2d1eff7bd367bc403817`.
- `candidate_A.onnx`: 2,861,609 bytes; SHA256 `68c7ec717737f1868014fbdf5d6328bdc4276764c3ddc8b1efe94f8afb4eed4f`.
- `candidate_B.onnx`: 2,861,609 bytes; SHA256 `30e9913e8dd03bea635d11b961371728f7e66465d26bcb27826c081246dc08bf`.
- `candidate_C.onnx`: 2,861,609 bytes; SHA256 `157097134ac67dd4380461517e512775cccb312930038edc9863365733f37fda`.

Total new strength-evaluation games: **3020**, plus 16 CPU-probe games. Raw per-game outcomes: `promotion/results.json`, `promotion/*_extension.json`, `promotion/payoff_matrix.json`. Source hashes and complete search configuration: `promotion/diagnostics.json`. Run scripts: `promotion_arena.py`, `promotion_extension.py`, `promotion_diagnostics.py`, `promotion_report.py`.

DO NOT UPLOAD — champion_v0 remains stronger
