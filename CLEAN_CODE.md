# Code quality and behavior preservation

This refactor applies the readability, DRY, KISS, single-responsibility,
fail-fast and behavior-preserving refactoring principles in the supplied
*Code Quality in the AI Era* BMW 2026 lecture presentation. The lecture PDF
is a local reference and is not redistributed in this repository.

## Scope

The 38 project-owned training, evaluation, replay and audit scripts have
consistent formatting and imports. Compressed statement chains were expanded
into readable control flow. Unused imports and dead calculations were removed.
The supplied `level-3/colony_one/` engine, scene, official validator, documentation
and play tools are kept unchanged. Network definitions, experiment seeds,
training budgets and exported model bytes are preserved.

The largest experiment scripts still contain their historical report templates
and experiment-specific configuration. They are not a new general-purpose RL
framework. Their CLI filenames remain compatible with existing experiment notes.

## Responsibilities

| Module | Responsibility |
|---|---|
| `contest_runtime.py` | Locate the bundled environment for root CLI scripts |
| `league_arena.py` | Paired seed tasks, official search, games and summaries |
| `replay_dataset.py` | Teacher NPZ serialization and canonical training state identity |
| `replay_learning.py` | Hash split, source/side sampling, masked losses and optimizer steps |
| `replay_train.py` | Assemble replay data, coordinate candidate fitting, archive/export candidates |
| `replay_reports.py` | Coordinate dataset, error-table, safety and final-candidate reporting stages |
| `tournament_statistics.py` | Shared Wilson confidence interval calculation |

Training identities intentionally exclude terminal flags. The oracle's distinct
identity includes them. Combining these formats would change saved keys and
held-out splits. The sampler also retains its original random draw order and
candidate-relative RNG streams; changing either would invalidate reproducibility.

The heuristic sweep now runs only through its CLI `main`, so importing its module
does not start hundreds of games. Invalid empty arenas, incomplete replay sources
and empty training/validation splits fail with descriptive errors.

## Checks

Install the existing training dependencies plus development tools:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\ruff.exe check --config pyproject.toml .
.\.venv\Scripts\ruff.exe format --config pyproject.toml --check .
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe level-3/tools/validate_submission.py model.onnx
```

Pass the root Ruff config explicitly: the supplied environment retains its own
configuration and is outside this refactor's lint/format scope.

Tests cover pre-refactor official MCTS traces, complete both-side games,
champion hashes, paired seeds, dataset round trips, held-out split disjointness,
side balancing, illegal-action gradients, state restoration, non-mutating oracle
queries and confidence intervals. The frozen traces were captured before the
structural changes. These checks establish regression coverage, not tournament
strength or proof of every possible game trajectory.

A separate local comparison executed the original and refactored A/B/C fitting
loops for two optimizer steps per candidate, batch size 128, on the same existing
1,475-row corpus and checkpoint. Losses, sampling counts and all 23 exported-model
state tensors matched exactly. Export was intercepted; scratch checkpoints stayed
under ignored `tmp/`. This was a parity check, not a replacement-model training run.
The local corpus/checkpoint are deliberately not required by the portable tests.

Measured verification is recorded in `artifacts/refactor_verification.json`.
Historical tournament reports retain the original experiment source hashes;
they have not been regenerated to imply new strength measurements.
