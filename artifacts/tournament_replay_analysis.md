# Tournament replay analysis

All 10 logs reconstructed exactly: 279 action-state instances. Original captures, redirects, firewall removals and final winners agree with the official engine.

| Replay | Actual winner | Actions | Terminal |
|---|---|---:|---|
| 10476 | CYAN | 26 | kernel_capture |
| 11000 | CYAN | 22 | kernel_capture |
| 11397 | MAGENTA | 32 | firewall |
| 11647 | MAGENTA | 28 | kernel_capture |
| 11732 | CYAN | 33 | kernel_capture |
| 11899 | MAGENTA | 28 | kernel_capture |
| 12400 | MAGENTA | 32 | kernel_capture |
| 13028 | MAGENTA | 20 | kernel_capture |
| 13155 | CYAN | 22 | kernel_capture |
| 13480 | CYAN | 36 | bare_kernel |

## Kernel-safety hypothesis

Four of five observed losses expose CYAN to an engine-proven Kernel capture within the next MAGENTA turn. The fifth loses to the firewall. Witness action sequences were executed and checked against the engine. No bodyguard-break-then-Kernel-capture witness occurs in these observed loss handoffs; this motif was not invented for the corpus.

The attack oracle enumerates the actual attacking side’s remaining legal actions; it never skips the defending side’s action or flips the board turn. The defense oracle enumerates all own remaining-turn completions and all opponent-turn replies. Separate labels distinguish Kernel death from terminal bare-Kernel losses. Firewall ring exposure is a stationary projection, not proof that escape is impossible.

Complete defense enumeration: 269 unique replay states, 1 unique-defense states. Exact safety is bounded to this turn/reply; surviving it does not prove an eventual win.

## Earliest supported critical errors in the examined windows

The last ten CYAN decision points in every loss were examined. Search-value gaps are estimates, not forced-loss proofs. Early opening gaps were independently checked with five paired MCTS800 seeds. These are earliest supported errors within the examined window, not a proof of the earliest global cause of defeat.

| Match | Ply | Played | Better alternative | Value played | Value alternative | Evidence |
|---|---:|---|---|---:|---:|---|
| 11397 | 29 | C6 -> D6 move | A1 -> B1 move | 0.224 | 0.879 | exact next-turn loss after played action; safe alternative exists |
| 11647 | 26 | C4 -> D4 move | B3 -> B4 move | -0.954 | -0.924 | exact next-turn loss after played action; safe alternative exists |
| 11899 | 25 | D4 -> E4 move | A3 -> B3 move | -0.954 | -0.922 | exact next-turn loss after played action; safe alternative exists |
| 12400 | 29 | E3 -> D2 move | B2 -> C2 move | 0.574 | 0.882 | deep-search value-gap estimate; not a forced-loss proof |
| 13028 | 2 | B2 -> B3 move | A3 -> B3 move | -0.295 | 0.158 | deep-search value-gap estimate; not a forced-loss proof |

The firewall example illustrates why the final move is too late: at ply 30 the Kernel has no safe legal turn completion, whereas ply 29 still has defenses. In match 11899, the final position at ply 26 is already beyond repair within this horizon; the preceding ply 25 is the relevant defensive decision.

## Search versus network

| Match / final CYAN ply | 25 | 50 | 100 | 200 | 400 | 800 |
|---|---|---|---|---|---|---|
| 11397 / 30 | miss | miss | miss | miss | miss | miss |
| 11647 / 26 | miss | miss | miss | miss | miss | miss |
| 11899 / 26 | miss | miss | miss | miss | miss | miss |
| 12400 / 30 | miss | miss | miss | miss | miss | safe |
| 13028 / 18 | miss | miss | miss | miss | miss | miss |

A miss at an already unavoidable state is not a search failure. See the exact safe-action lists in `replay_training/search_diagnosis.json`. At the earlier critical decisions, 11397 and 12400 become safe at MCTS400; 11899 becomes safe at MCTS800. The defendable 11647 state is missed even at MCTS800. This supports both search-budget sensitivity and bad learned priors/value estimates. It does not establish that network capacity is inadequate.

## Teachers, counterfactuals and controlled training

Every replay action received MCTS400 visit targets. The last six CYAN decisions in wins and last ten in losses also received top-four-alternative child reanalysis. Actual losing alternatives are retained as hard negatives; safe alternatives remain distinct counterfactual records. Leaf values are corrected only when official legal transitions prove an immediate Kernel capture, during dataset generation. The exported models contain no oracle or added tactical rules.

All candidates use the same 709,506-trainable-parameter compact architecture and exact champion weights, 12 epochs × 24 minibatches of 128, AdamW at 1e-4, and the same training seed. Requested source sampling is 30% standard self-play, 25% replay losses, 20% counterfactuals, 15% replay wins, 10% historical retention. Source/side sampling and exact-state deduplication are recorded. B/C use at most 2× internal loss-sample weights for high-risk cases. C adds 0.2× training-only auxiliary BCE; its head is not exported.

The replay corpus includes 28 natural positions one, two or three turns before firewall transitions. Kernel ring exposure is present in two instances, with only one defendable critical fixture. This is a limited firewall curriculum and does not justify broad firewall-generalization claims.

Held-out training metrics split exact canonical state hashes modulo ten. Related states from the same games can occur on both sides of that split; only fresh full-game arenas measure generalization.

| Model | Fixed original failures | Retained original winning fixtures | Kernel safety | Firewall strong-safe-mass accuracy |
|---|---|---|---:|---:|
| champion | 0/9 | 28/28 | 86.25% | 0.00% |
| A | 3/9 | 27/28 | 88.75% | 0.00% |
| B | 3/9 | 26/28 | 88.75% | 0.00% |
| C | 3/9 | 26/28 | 88.75% | 0.00% |

Winning retention uses exact own-turn wins when available and otherwise safe teacher-top-three agreement, a regression proxy. It does not claim an eventual win for every fixture. The fixed-fixture suite was used for training and diagnosis; it is not an independent hold-out.

Detailed provenance: `tournament_replay_dataset.npz`, `critical_error_table.csv`, `kernel_safety_report.json`, `firewall_report.json`, `tactical_regression.json`, and `replay_training/` raw teacher/training reports.
