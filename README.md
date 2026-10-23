# Cloudflight Coding Contest 2026 — COLONY: ONE

Policy-value model training and evaluation for Levels 3 and 4.

## Submission

Upload **`model.onnx` from the repository root**. This is the selected Level 4
self-play champion, validated with the supplied checker. It scored 39/40
against the Level 3 model and 39/40 against GreedyAgent in local, side-balanced
evaluation with 100 MCTS simulations per action.

The requested larger residual network was trained, but its challengers failed
the 55/100 promotion gate. The stronger compact champion was retained.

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

## Validate locally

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
models, console logs, and original contest archives are intentionally excluded
from Git. Reports are retained; references to generated checkpoints or logs in
the solution notes describe local training artifacts, not files in the repository.
Continuing an existing training run requires its local replay and checkpoints.
