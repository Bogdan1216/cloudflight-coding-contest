# Level 3 solution

Final artifact: `model.onnx` (1,513,437 bytes; opset 17; embedded weights).
There is also an identical copy in the workspace root.

The supplied validator prints **ACCEPTED**. Fresh-seed evaluation of this exact
ONNX artifact won **87/100 games** as CYAN against the supplied GreedyAgent,
using `MCTSConfig(simulations=60)` with its default opening temperatures, root
noise, batch size, and all other referee settings. Seeds: 200000–200099.
The separate validator-seed-0 match was also a win (32 actions).
These are local measurements, not a guaranteed server win.

## Implementation

- `colony_one/baselines.py` contains the actual GreedyAgent. All legal actions,
  captures, bodyguards, firewall changes, and terminal results come from the
  supplied engine and MCTS; the solution duplicates no game rules.
- `colony_one/scene.json` is the unmodified starting scene: CYAN Kernel A1,
  Ping B4, Exploit D2; MAGENTA Kernel H8, Ping G5, Exploit E7.
- `training_games.py` runs CYAN referee MCTS against the actual greedy opponent.
  Bootstrap evaluation uses material and centrality heuristics, with a capture
  and centrality policy prior. These are preferences, not legality rules.
- `train_level3.py` builds a 372,961-parameter PyTorch MLP: 1024 → 96 → 64,
  with a 4096-logit policy head and 64 → 32 → 1 value head. It learns residuals
  over the prior. The final value is tanh-bounded and squeezed to `(batch,)`.
- Policy training uses legal-mask cross-entropy against CYAN MCTS visit counts.
  Opponent-position policy targets use the masked bootstrap prior. Both sides'
  value targets use actual greedy-match outcomes in side-to-move perspective.
- An eight-setting prior sweep selected material weight 1.0 and Kernel
  centrality weight 0.25. It scored 53/60 on the sweep seeds, versus 45/60 for
  the initial prior. Bootstrap collection then won 346/400 games.
- Training used 400 bootstrap games plus three rounds of 100 additional games.
  Checkpoint selection used seeds 100000–100039, separate from training and
  the final evaluation. Checkpoint scores were 32, 36, 33, and 35 wins out of 40.
  The selected checkpoint is the first improvement round (500 games of data).
- Export has dynamic batch axes on input and both outputs. Exporter Constant
  nodes are converted to embedded initializers to satisfy the shipped allow-list;
  shape/index arguments remain constants. No checker or engine was modified.
- PyTorch/ONNX comparisons passed for batches 1, 8, and 16; maximum policy
  difference was 1.91e-6 and maximum value difference was 5.96e-8.

## Reproduce

From this directory, using the workspace's `.venv` Python (or a compatible
Python environment with `training-requirements.txt` installed):

```powershell
..\.venv\Scripts\python.exe generate_bootstrap.py --games 400
..\.venv\Scripts\python.exe train_level3.py --bootstrap bootstrap.npz --games 100 --iterations 3 --eval-games 40 --epochs 14
..\.venv\Scripts\python.exe evaluate_level3.py model.onnx --games 100 --seed 200000
..\.venv\Scripts\python.exe tools/validate_submission.py model.onnx
```

`training_report.json`, `evaluation_report.json`, `parity_report.json`,
`prior_sweep.json`, and `validation.log` contain the recorded results.
