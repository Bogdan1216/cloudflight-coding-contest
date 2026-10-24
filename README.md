# Cloudflight Coding Contest 2026 — AI Track: COLONY: ONE

My solution for the **Artificial Intelligence (AI) track of Cloudflight Coding
Contest 2026**, by [Bogdan1216](https://github.com/Bogdan1216).

The project develops policy-value game agents for Levels 3 and 4 using
reinforcement learning, Monte Carlo Tree Search (MCTS), PyTorch and ONNX.
The supplied contest environment in `level-3/` retains its original authorship
and [license](level-3/LICENSE).

## Submission

Upload **`model.onnx` from the repository root**. This is the selected Level 4
self-play champion, validated with the supplied checker. It scored 39/40
against the Level 3 model and 39/40 against GreedyAgent in local, side-balanced
evaluation with 100 MCTS simulations per action.

The requested larger residual network was trained, but its challengers failed
the 55/100 promotion gate. The stronger compact champion was retained.

## Latest replay-trained challenger

The latest controlled A/B/C experiment reconstructed all ten tournament logs
through the official engine and ran 3,140 fresh strength-evaluation games with
official Level 4 MCTS100 settings. Candidate C was the best challenger:

- 120/200 wins in qualification; 58% CYAN and 62% MAGENTA.
- 60/100 wins in the independent hold-out; 62% CYAN and 58% MAGENTA.
- Official ONNX validation: ACCEPTED; 2,861,609 bytes, opset 17.

It was **not promoted**: it fixes only 3/9 originally failing tactical fixtures
and still fails the critical firewall policy test. Root `model.onnx` remains
the existing champion. Publishing this repository does not deploy a model to
the tournament.

| Artifact | Role | SHA256 |
|---|---|---|
| `model.onnx` | Current submission | `d8e41cf7bfe16dc1b9565a9ba50b3853bd9f3992eb9c2d1eff7bd367bc403817` |
| `artifacts/champion_v0.onnx` | Archived champion | Same bytes as current submission |
| `artifacts/champion_before_replay_training.onnx` | Frozen replay-training baseline | Same bytes as current submission |
| `artifacts/candidate_C.onnx` | Best replay-trained challenger; not approved for deployment | `a8886f552db6c6c795521e0d0b904333c8e851f969e820a9888df5fa52275c81` |

The same champion bytes at different paths share one Git blob. Rejected models,
replay buffers, checkpoints, raw game traces and console logs stay local.
Candidate A/B artifacts and historical opponent weights mentioned in reports
are local experiment outputs, not files included in this repository.

- [`artifacts/final_candidate_report.md`](artifacts/final_candidate_report.md):
  current qualification, hold-out, league results and deployment decision.
- [`artifacts/tournament_replay_analysis.md`](artifacts/tournament_replay_analysis.md):
  replay reconstruction, critical errors and search-budget diagnosis.
- [`artifacts/tactical_regression.json`](artifacts/tactical_regression.json):
  permanent tactical fixtures and measured model behavior.
- [`artifacts/arena_payoff_matrix.csv`](artifacts/arena_payoff_matrix.csv):
  both-side league matchup results.

`audit_level4.py` and its report helpers establish the baseline. The
`replay_*.py` scripts reconstruct logs, build engine-based safety labels,
reanalyze positions, train controlled candidates and run fresh arenas.
Continuing these experiments requires the local tournament logs, PyTorch
checkpoint, replay arrays and historical opponent models referenced by the
scripts. JSON/CSV/Markdown reports are retained as evidence; historical
reports apply to their recorded hashes, since candidate filenames were reused
between experiments.

## Project

- [`level-3/SOLUTION.md`](level-3/SOLUTION.md): Level 4 implementation and selection details.
- [`level-3/level4_resnet/selection.json`](level-3/level4_resnet/selection.json): final artifact hash and results.
- [`level-3/level4_resnet/final_evaluation.json`](level-3/level4_resnet/final_evaluation.json): final opponent suite.
- [`level-3/SOLUTION_LEVEL3.md`](level-3/SOLUTION_LEVEL3.md): historical Level 3 results.
- [`level-3/README.md`](level-3/README.md): supplied environment documentation.
- [`level-3/LICENSE`](level-3/LICENSE): supplied environment license; retain with its sources.

The `level-3` directory contains the existing environment and training pipeline;
its active scene is now Level 4. The original Level 3 scene and evaluation model
are preserved separately.

## Local replay files and publication privacy

Tournament replay inputs stay outside Git. The replay tools read them from
`COLONY_REPLAY_DIR`, or from the current user's `Downloads` directory when that
variable is unset. For example, set your own input directory before running
the pipeline:

```powershell
$env:COLONY_REPLAY_DIR = "D:\contest-replays"
.\.venv\Scripts\python.exe replay_reconstruct.py
```

Host-specific paths in published reports have been normalized to repository
paths. Historical source hashes identify the original experiment snapshots;
model hashes still identify the unchanged ONNX bytes. Git authorship uses the
public GitHub handle and GitHub `noreply` address.

## Validate locally

Code layout, lecture principles applied, and regression checks are documented in
[`CLEAN_CODE.md`](CLEAN_CODE.md). The official environment and current model bytes
are preserved by the refactor.

From the repository root on Windows:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r level-3/training-requirements.txt
.\.venv\Scripts\python.exe level-3/tools/validate_submission.py model.onnx
```

Some training/evaluation scripts expect a working model inside `level-3`:

```powershell
Copy-Item model.onnx level-3/model.onnx
```

The Python environment, replay buffers, PyTorch checkpoints, intermediate
models other than the selected challenger and champion snapshots, console logs,
raw JSONL/pickle game traces, and original contest archives are intentionally excluded
from Git. Reports are retained; references to generated checkpoints or logs in
the solution notes describe local training artifacts, not files in the repository.
Continuing an existing training run requires its local replay and checkpoints.
