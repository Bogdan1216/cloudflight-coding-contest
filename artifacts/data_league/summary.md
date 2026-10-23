# Compact data/opponent experiment

No promotion; champion_v0 and model.onnx remain byte-identical.

| Candidate | Champion | Adversary 1 | Adversary 2 | Level 3 | Greedy |
|---|---:|---:|---:|---:|---:|
| A | 43/80 | 28/40 | 25/40 | 17/20 | 19/20 |
| B | 40/80 | 25/40 | 25/40 | 17/20 | 17/20 |
| C | 38/80 | 21/40 | 24/40 | 16/20 | 17/20 |

Control champion scores on the same seeds: calibrated_adversary: 22/40, second_adversary: 15/40, level3: 14/20, greedy: 19/20.

Review ranking by worst adversarial matchup then champion score: ['A', 'B', 'C']. This is exploratory selection, not a promotion decision.

All three main seeds use the same fixed multi-source replay and state-group heldout split. Source/side/phase draw counts, separate losses, calibration, deeper-search agreement, matched-control paired bootstrap intervals, checkpoint hashes and latency are in candidate reports.

Limitations: small arena samples; three-seed selection on these arenas needs fresh final confirmation. Exploiter C had positive point scores on both blocks, but its confidence interval must be checked before claiming a reliable edge. Next-cycle mining is saved separately and was not consumed by these completed candidates.

Reanalysis cost and target acceptance are in reanalysis_report.json. Improved search values were saved as diagnostics; value training kept actual outcomes or engine-proven terminal labels.

Reproduce with `.venv/Scripts/python.exe train_data_league.py`, then `league_control.py`, then `summarize_data_league.py`. No script promotes or overwrites the submission.
