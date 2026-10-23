# Level 4 champion audit

Audit only: no training, export, architecture change, or submission modification.

- Immutable champion: `artifacts/champion_v0.onnx`; SHA256 `d8e41cf7bfe16dc1b9565a9ba50b3853bd9f3992eb9c2d1eff7bd367bc403817`.
- Size: 2,861,609 bytes; trainable parameters: 709,506; official validator: **ACCEPTED**.
- CPU median latency (batch 1 / 8 / 16): 0.147 ms / 0.355 ms / 0.587 ms.
- 1040 primary games; 13 distinct opponent/configurations; 40 paired seeds each.
- The raw run completed 1,120 games. An additional 80-game initial-Level-4 control was discovered to be functionally identical to Level 3 (identical base weights, zero added output heads, exact policy/value agreement). It is excluded from primary statistics and future benchmark scheduling; raw records remain in games_all_completed.jsonl.
- Official engine and MCTSConfig(simulations=100), all other settings unchanged. Independent player-role RNG streams are swapped with colours.
- Strength below is measured against local checkpoints, not a live tournament rating.

| Opponent | Overall | Paired 95% CI | CYAN | MAGENTA | Unique traces |
|---|---:|---:|---:|---:|---:|
| greedy | 77/80 (96.2%) | 91.2%–100.0% | 38/40 | 39/40 | 80 |
| level3_baseline | 69/80 (86.2%) | 78.8%–93.8% | 35/40 | 34/40 | 80 |
| level4__candidate_0 | 62/80 (77.5%) | 67.5%–86.2% | 30/40 | 32/40 | 80 |
| level4__candidate_2 | 43/80 (53.8%) | 43.8%–63.7% | 22/40 | 21/40 | 80 |
| level4__candidate_3 | 48/80 (60.0%) | 50.0%–70.0% | 27/40 | 21/40 | 80 |
| level4_resnet__best_challenger | 35/80 (43.8%) | 32.5%–55.0% | 16/40 | 19/40 | 79 |
| level4_resnet__calibrated_0_2 | 34/80 (42.5%) | 31.2%–55.0% | 14/40 | 20/40 | 80 |
| level4_resnet__calibrated_0_3 | 32/80 (40.0%) | 28.7%–51.2% | 12/40 | 20/40 | 80 |
| level4_resnet__calibrated_1_2 | 41/80 (51.2%) | 41.2%–61.3% | 21/40 | 20/40 | 79 |
| level4_resnet__candidate_0 | 52/80 (65.0%) | 55.0%–75.0% | 24/40 | 28/40 | 80 |
| level4_resnet__candidate_1 | 44/80 (55.0%) | 43.8%–66.2% | 16/40 | 28/40 | 79 |
| level4_resnet__candidate_2 | 58/80 (72.5%) | 62.5%–82.5% | 28/40 | 30/40 | 78 |
| self | 41/80 (51.2%) | 40.0%–62.5% | 22/40 | 19/40 | 79 |

## Concrete loss evidence

404 losses across the full local suite (including self-play); categories overlap.

- tactical_kernel_loss: **359**.
- strong_policy_search_disagreement_before_loss: **189**.
- recent_bodyguard_sacrifice_before_loss: **160**.
- optimistic_value_before_loss: **134**.
- material_deficit_at_least_one_ice_value: **101**.
- bare_kernel_endgame_loss: **43**.
- opening_loss_within_official_warmup: **5**.
- late_game_round_16_or_later: **4**.
- firewall_failure: **2**.

- 359 losses ended in a Kernel capture within the next opponent turn after the last champion decision.
- 32 of these had last raw value >= 0.7; 49 had a positive non-Kernel material lead.
- Missed immediate winning actions at the last champion decision: 0 (enumerated with engine step).
- Terminal reasons are read from the engine execution branch. Bodyguard flags record actual redirects, not inferred causal failures.
- Every loss has seed, side, length, round/stage, terminal material, Kernel/guard history, last 8 actions, value/entropy trajectories and root priors/visits/Q in `games.jsonl`.

## Hard states

`hard_states.npz` contains **2756 deduplicated states**; reasons and all game provenance are embedded as non-pickled Unicode JSON arrays.
Exact observation overlap with historical replay: **6.9%**; this is a coverage measure, not a generalization test.
Full round metadata is stored because urgency alone aliases rounds. Repeated states with different outcomes retain every outcome in `occurrences`.

## Diagnosis and supported improvements

A capacity bottleneck is **not established**. The compact model has fixed priors and a warm start; the failed CNN does not. Previous results cannot isolate architecture.
The champion is not uniformly dominant over historical CNNs: several calibrated variants have better point scores on these seeds. Their intervals are wide, so this does not establish a globally stronger replacement or a live rank.
Historical-pool score excluding self (descriptive fixed mix only): 595/960; CYAN 59.0%, MAGENTA 65.0%. The paired side-gap interval is [-0.12708333333333335, 0.012499999999999997]; it includes zero.
Value/search and data coverage warrant controlled follow-up using the measured tactical loss and disagreement states. The audit does not establish a single causal bottleneck or justify replacing the champion.

1. Keep champion_v0 and this fixed benchmark as promotion baseline. Evidence: Immutable artifact, independent paired RNG streams, SHA-deduplicated opponents, pair-level confidence intervals.
2. Use the calibrated historical CNNs as adversarial opponents and stratify promotions by side; do not rely on GreedyAgent or Level 3 alone. Evidence: This benchmark includes calibrated-model matchups where champion point scores are below 50%, despite strong greedy/Level 3 results; intervals and per-side records are retained.
3. Before future training, use official-engine terminal checks to label the exact winning leaf states, especially post-bodyguard-redirect and two-action threats; then evaluate a controlled compact-value update with unchanged priors and architecture. Evidence: 61 observed immediate-win leaf checks had negative attacker value; redirect continuations are not retained by the official search.
4. Inspect/relabel the saved imminent-Kernel-loss and optimistic hard states using deeper official-engine analysis before any training. Evidence: 359 imminent capture losses; 32 had last raw value >= 0.7.
5. Retain fixed priors/warm-start control when evaluating architecture changes. Evidence: Previous compact-vs-CNN experiments conflate architecture with priors and initialization.
6. Expand future data/opponent coverage using the hard-state dataset, with explicit round/side/actions_left metadata. Evidence: 2756 hard states; exact observation overlap with old replay is 6.9%.
7. Measure candidate promotions on fresh paired seeds; report sides separately and keep search settings fixed. Evidence: Prior self-match role swaps reused identical RNG streams and necessarily repeated each actual game.

## Audit findings in the old pipeline

- Both teams used default_rng(seed). In self-matches swapping labels repeated the same actual game, forcing exactly 50%; this was not an independent self-strength test.
- The compact evaluator adds fixed material/centrality values and capture/movement priors; the residual model learned from scratch. Model size was not the only variable.
- Compact value residual is tanh-limited, but its explicit material term can saturate the output. Measured tactical examples, rather than the formula alone, must guide changes.
- Training used a minimum sampling temperature 0.25 beyond referee warmup; evaluation correctly used the referee schedule. This distribution difference is intentional but must be tracked.
- Existing replay stores observations/outcomes but no explicit round number; urgency is not a unique round identifier.
- The official validator certifies its own contract and 60-simulation resource match, not live Level 4 strength.

## Limits

- No live opponent models or live rating data are available; rank or tournament-wide strength cannot be inferred.
- Historical models are a correlated, selection-biased opponent pool, not the tournament field.
- 40 seeds per opponent: report paired confidence intervals and side uncertainty, not exact latent win probabilities.
- Root W/N is an empirical search estimate. Node.leaf_value is not the root network value for normal expanded nodes.
- Categories are observational flags; bodyguard sacrifices may be optimal, not protection bugs.
- Parallelism is across independent games; each model/search remains CPU-only with one ORT thread. Match wall times under contention are not server resource benchmarks.
- No training, export, architecture modification, model replacement, or engine/search source change was performed.

## Exact tactical checks and the referee-search blind spot

- In 359 sampled terminal-attack positions, the actual winning action was verified by engine step.
- The champion evaluator gave the attacker a **negative value in 61 cases**, including **35 at or below -0.7**, despite a legal immediate win. These are exact tactical value errors, not merely eventual-outcome calibration errors.
- In the official MCTS, a bodyguard redirect uses `_child(cache=False)`. That continuation is discarded after its leaf evaluation, so revisiting the edge cannot deepen the same continuation. The model must recognize these leaf tactics; increasing model size or merely repeating that redirect search does not by itself fix it.
- 37 sampled winning attacks followed a bodyguard redirect; 5 such post-redirect leaves were incorrectly assigned negative attacker value.
- Other traced two-action threats were visited only once and left at an incorrect negative attacker value. That supports a combined tactical-value and finite-search-coverage diagnosis. It does not prove that policy alone or capacity is the cause.
- The hard-state NPZ additionally stores 242 exact winning leaf states under `exact_tactical_*` arrays, with engine-verified value +1, legal masks, winning action and explicit timing/side metadata.
- Representative tree-edge traces and all exact tactical checks are in `tactical_checks.json`. No search code was changed.
- Example: level4_resnet__candidate_0, seed 3100032, champion CYAN, ply 22, move D4 -> F6: raw 0.997, root 0.928; E3 -> C2 then C2 -> A1.
- Example: level4_resnet__candidate_0, seed 3100017, champion CYAN, ply 34, move C3 -> D4: raw 0.997, root 0.971; D5 -> D4 then D5 -> D4.
- Example: level4_resnet__calibrated_0_3, seed 3100015, champion MAGENTA, ply 28, move E5 -> E4: raw 0.988, root 0.967; B3 -> C3 then C3 -> F6.

Reproduce: `.venv/Scripts/python.exe audit_level4.py --pairs 40 --workers 4 --seed 3100000`.
Use `--resume` to reuse matching completed game cache entries. Use `--report-only` to rebuild reports from the verified engine/scene/configuration cache without new benchmark games. The immutable baseline is never overwritten.
