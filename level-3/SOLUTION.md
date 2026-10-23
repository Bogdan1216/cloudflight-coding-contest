# Level 4 tournament training

**Selected model:** the stronger compact Level 4 self-play champion is retained.
The requested residual challengers scored 34/100, 35/100, and 28/100 against it;
the strongest calibrated challenger scored 45/100 on separate qualification
seeds. None passed the required 55/100 promotion gate. Its separate artifact is
`level4_resnet/best_challenger.onnx` (4.70 MiB); it is not the selected submission.

Fresh-seed evaluation of the selected submission at 100 simulations scored
**39/40 against the Level 3 model and 39/40 against GreedyAgent**, with
20 games as each colour per opponent. The final submission is 2,861,609 bytes.

The workspace root `model.onnx` is the selected submission. Selection retains
the incumbent whenever a challenger fails its promotion match. The original
Level 3 artifact is preserved as `level3_baseline.onnx`; its scene is preserved
as `colony_one/scene_level3.json`. The active `colony_one/scene.json` is the
provided Level 4 scene, byte-for-byte.

## Requested residual network

`train_level4_resnet.py` implements the approved architecture:

- 16-plane input; 64-channel 3×3 stem and ReLU.
- Four residual blocks, each containing two 64-channel 3×3 convolutions;
  no BatchNorm.
- Policy: 1×1 convolution 64→32, ReLU, flatten, linear 2048→128,
  ReLU, linear 128→4096 raw logits.
- Value: 1×1 convolution 64→16, ReLU, flatten, linear 1024→128,
  ReLU, linear 128→1, tanh, squeeze to `(batch,)`.

It has 1,229,809 parameters and serializes to **4,925,524 bytes**, below 5 MiB.
The original direct policy projection would exceed the limit by itself.

Training uses AdamW (lr 1e-3, weight decay 1e-4), batches of 128,
gradient clipping, and a 100,000-position reservoir replay buffer. Fits sample
up to 20,000 examples uniformly from the full reservoir to bound fit memory;
earlier games remain eligible. Both sides' policy targets are normalized
MCTS visits, masked by engine legal masks; value targets are actual terminal
results from the recorded side's perspective.

The replay is warm-started from 400 earlier Level 4 self-play games, followed
by 80 bootstrap games against actual GreedyAgent and the preserved Level 3
model. Later rounds are primarily self-play, with historical opponents mixed
in and both colours represented. New training games use **50 simulations**;
legacy replay contains earlier 100-simulation self-play targets.

All evaluations use **100 simulations**, the referee's default opening
noise/temperatures, and paired colours. Residual candidates face the current
best for **100 games** and promote only at **55 or more wins**. Separate
Level 3 and greedy evaluations are also recorded. A small policy-logit
calibration screen is kept separate from its fresh-seed 100-game qualification.
Failed candidates never replace the incumbent.

## Engine and export

The environment owns all legal moves, shooting, captures, bodyguards,
firewall changes, turn changes, and terminal results. No game rules are
duplicated. `encoding.action_index` and `encoding.decode_action` handle both
colours and infer shot versus move from the board. Daemon adjacency shooting
uses all eight neighbours, while its sliding movement is orthogonal; Trace
shots have a minimum diagonal distance of two; Ice slides in all eight directions.

Exports use opset 17, dynamic batches on every interface tensor, embedded
float32 weights, and value shape `(batch,)`. Exporter literals are moved to
initializers because the supplied allow-list rejects Constant nodes. The
official checker and engine are unmodified.

## Files and reproducibility

- `level4/training_report.json`: compact champion's four initial self-play rounds.
- `level4_resnet/training_report.json`: requested residual candidate evaluations.
- `level4_resnet/qualification_report.json`: calibrated candidate's independent gate.
- `level4_resnet/final_evaluation.json`: separate final opponent suite, including artifact hash.
- `level4_resnet/final_validation.log`: official validation of the selected submission.
- `level4_resnet/selection.json`: selected model and the reason for retaining/promoting it.

From this directory, the training commands used were:

```powershell
..\.venv\Scripts\python.exe train_level4.py --iterations 4 --games 100 --epochs 8
..\.venv\Scripts\python.exe train_level4_resnet.py --iterations 3 --games 80 --epochs 12 --bootstrap-games 80
..\.venv\Scripts\python.exe final_evaluate_level4.py
..\.venv\Scripts\python.exe tools/validate_submission.py model.onnx
```

`--resume` continues the residual model and persisted replay rather than
starting again. Generated checkpoints, replay, logs, and reports remain local.
`SOLUTION_LEVEL3.md` records the previous level's historical results.
Local results measure the supplied opponents; they do not establish a live
tournament rating against other teams.
