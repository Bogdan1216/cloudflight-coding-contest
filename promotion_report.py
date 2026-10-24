"""Render measured promotion evidence; never copy, train or upload a model."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
OUT = ART / "promotion"


def pct(x):
    return f"{100 * x:.2f}%"


def interval(x):
    return f"{pct(x[0])}–{pct(x[1])}"


def main():
    raw = json.loads((OUT / "results.json").read_text())
    matrix = json.loads((OUT / "payoff_matrix.json").read_text())
    diag = json.loads((OUT / "diagnostics.json").read_text())
    measured = {k: v.get("combined_v0", v["v0"]) for k, v in diag["candidates"].items()}
    holdouts = [k for k, v in raw.items() if "final_holdout" in v]
    assert len(holdouts) == 1
    best = holdouts[0]

    def gate(m):
        sides = m["sides"]
        games = sum(x["games"] for x in sides.values())
        rate = sum(x["wins"] for x in sides.values()) / games
        return (
            rate >= 0.56
            and min(x["rate"] for x in sides.values()) >= 0.52
            and m["overall_wilson95"][0] > 0.5
        )

    # A passing candidate requires the original runner's exact-file final validation.
    finalists = [k for k, m in measured.items() if gate(m)]
    original = (ART / "PROMOTION_DECISION.md").read_text(encoding="utf-8")
    promoted = original.rstrip().endswith(
        "UPLOAD tournament_champion_v1.onnx"
    ) and not original.rstrip().endswith("DO NOT UPLOAD — champion_v0 remains stronger")
    if promoted:
        assert best in finalists and gate(diag["candidates"][best]["final_holdout"])
    else:
        assert not (ART / "tournament_champion_v1.onnx").exists()
    decision = (
        "UPLOAD tournament_champion_v1.onnx"
        if promoted
        else "DO NOT UPLOAD — champion_v0 remains stronger"
    )
    lines = [
        "# Promotion decision",
        "",
        "The challengers do not qualify for replacement."
        if not promoted
        else "The challenger passed the predeclared promotion gates.",
        "",
        "No training, architecture changes, upload or submission overwrite was performed during this assessment. "
        "Champion v0 remains archived byte-for-byte.",
        "",
        "## Direct qualification against champion v0",
        "",
        "| Candidate | Wins/games | Overall | CYAN | MAGENTA | Wilson 95% | Gate |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for k, m in measured.items():
        n = sum(v["games"] for v in m["sides"].values())
        w = sum(v["wins"] for v in m["sides"].values())
        lines.append(
            f"| {k} | {w}/{n} | {pct(w / n)} | {pct(m['sides']['CYAN']['rate'])} | {pct(m['sides']['MAGENTA']['rate'])} | {interval(m['overall_wilson95'])} | {'PASS' if gate(m) else 'FAIL'} |"
        )
    lines += [
        "",
        "Gate: overall ≥56%, each side ≥52%, Wilson lower bound >50%. "
        "B and C received 200 additional fresh games each after the initial 200-game samples; "
        "A was rejected at 200 because its interval was below the target strength.",
        "",
        "B’s overall edge does not overcome its measured MAGENTA regression. "
        "The extra games were evaluation only; weights remained frozen.",
        "",
        "## Both-side league payoff matrix",
        "",
        "Each cell is 80 games, 40 per side, with common paired seeds across model rows. "
        "Worst is the minimum observed opponent rate, a conservative pure-strategy worst-case score; "
        "80-game league cells are screening estimates, not proof of ordering.",
        "",
        "| Model | Historical | Retained exploiter | Distinct reject | Second adversary | Level 3 | Greedy | Worst |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    opponents = list(matrix["v0"])
    for k, row in matrix.items():
        lines.append(
            "| "
            + k
            + " | "
            + " | ".join(pct(row[o]["rate"]) for o in opponents)
            + " | "
            + pct(min(v["rate"] for v in row.values()))
            + " |"
        )
    lines += ["", "Opponent files:", ""]
    opponent_paths = {
        "Historical": "level-3/level4/candidate_0.onnx",
        "Retained exploiter": "artifacts/data_league/exploiter_C.onnx",
        "Distinct reject": "level-3/level4_resnet/calibrated_0_3.onnx",
        "Second adversary": "level-3/level4_resnet/best_challenger.onnx",
        "Level 3": "level-3/level3_baseline.onnx",
        "Greedy": "official colony_one.baselines.GreedyAgent",
    }
    lines += [f"- {k}: `{v}`." for k, v in opponent_paths.items()]
    h = diag["candidates"][best]["final_holdout"]
    hs = h["sides"]
    hn = sum(v["games"] for v in hs.values())
    hw = sum(v["wins"] for v in hs.values())
    lines += [
        "",
        "## Untouched final hold-out",
        "",
        f"Candidate {best} was selected by the strongest minimum league rate, with direct-v0 rate as tie-breaker. "
        "Selection used discovery and league games only. No model tuning followed hold-out exposure.",
        "",
        f"Fresh hold-out: **{hw}/{hn} ({pct(hw / hn)})**; CYAN {pct(hs['CYAN']['rate'])}; "
        f"MAGENTA {pct(hs['MAGENTA']['rate'])}; Wilson 95% {interval(h['overall_wilson95'])}. "
        f"Hold-out gate: {'PASS' if gate(h) else 'FAIL'}.",
        "",
        "## Opening variance and confidence",
        "",
        "| Candidate | Unique opening hashes / games | Largest opening share | Paired-seed bootstrap 95% |",
        "|---|---:|---:|---|",
    ]
    pooled = diag["candidates"][best]["all_v0_including_holdout"]
    ps = pooled["sides"]
    pn = sum(x["games"] for x in ps.values())
    pw = sum(x["wins"] for x in ps.values())
    pooled_text = (
        f"For completeness, all candidate {best} versus v0 games pooled: {pw}/{pn} "
        f"({pct(pw / pn)}), CYAN {pct(ps['CYAN']['rate'])}, MAGENTA {pct(ps['MAGENTA']['rate'])}, "
        f"Wilson 95% {interval(pooled['overall_wilson95'])}. This pooled number is descriptive; "
        "it does not replace the separate qualification and hold-out gates."
    )
    # Place the descriptive pooled result before the opening-variance section.
    index = lines.index("## Opening variance and confidence")
    lines[index:index] = [pooled_text, ""]
    for k, m in measured.items():
        n = sum(v["games"] for v in m["sides"].values())
        lines.append(
            f"| {k} | {m['unique_openings']}/{n} | {pct(m['largest_opening_share'])} | {interval(m['paired_seed_bootstrap95'])} |"
        )
    lines += [
        "",
        "Hashes cover the first eight played actions, including team and formatted official action. "
        "Four ordered seed-block rates, repeated openings, and per-side confidence intervals are in "
        "`promotion/diagnostics.json`. Diversity shows the arenas did not repeat one deterministic opening. "
        "It does not establish robustness to all possible openings. Wilson intervals are the requested "
        "nominal binomial intervals; the bootstrap resamples whole two-game seed pairs.",
        "",
        "## Format and CPU measurements",
        "",
        "| Candidate | Bytes | Opset | Official validation | Batch 1 ms | Batch 8 ms | Batch 16 ms |",
        "|---|---:|---:|---|---:|---:|---:|",
    ]
    for k, r in raw.items():
        latencies = r["latency_ms"]
        lines.append(
            f"| {k} | {r['bytes']:,} | {r['opset']} | {'ACCEPTED' if r['accepted'] else 'REJECTED'} | {latencies['1']:.3f} | {latencies['8']:.3f} | {latencies['16']:.3f} |"
        )
    lines += [
        "",
        "CPU latency is the mean of 200 calls after 20 warm-up calls, using official OnnxEvaluator "
        "and real saved observations. All candidate graphs have one dynamic FLOAT input [batch,16,8,8], "
        "FLOAT policy [batch,4096], FLOAT value [batch], embedded weights and accepted operators. "
        "Exact signatures and operators are in diagnostics; unabridged validator outputs are in "
        "`promotion/{A,B,C}_validation.txt`. The Windows validator reports approximate resource checks; "
        "it cannot reproduce Linux hard limits. No limit failure occurred in these local official checks.",
        "",
        "## Reproducibility and preserved bytes",
        "",
        "Official engine and scene are unchanged. `MCTSConfig(simulations=100)` retains c_puct=1.5, "
        "batch_size=8, virtual_loss=1, root Dirichlet alpha=0.3/epsilon=0.15, warm-up temperatures "
        "(1.0,0.5) over two four-action blocks, and disabled adaptive simulations. "
        "Rules, encoding and legal actions come directly from the official environment.",
        "",
        "Seeds: discovery 11,000,000–11,000,099; league 12,000,000–12,000,039; "
        "hold-out 13,000,000–13,000,049; B/C extension 14,000,000–14,000,099. "
        "These ranges are disjoint from the training and previous arena ranges. "
        "Every seed swaps candidate CYAN/MAGENTA with independent role-based RNG streams.",
        "",
    ]
    runtime = json.loads((OUT / "runtime.json").read_text())
    lines += [
        f"Additional Level 4 CPU probe: {len(runtime)} fresh games, seeds 15,000,000–15,000,001, "
        f"MCTS100 with the same defaults. Maximum whole-game process CPU "
        f"{max(r['process_cpu_seconds'] for r in runtime):.3f} s; maximum per-side search CPU "
        f"{max(max(r['search_cpu_seconds'].values()) for r in runtime):.3f} s. "
        "This is observed local headroom, not a bound on every tournament game. "
        "Probe outcomes are not used to select the model; details are in `promotion/runtime.json`.",
        "",
    ]
    for k in ("champion_v0", "candidate_A", "candidate_B", "candidate_C"):
        p = ART / f"{k}.onnx"
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        if k.startswith("candidate_"):
            assert digest == raw[k[-1]]["sha256"], "Candidate bytes changed during evaluation"
        lines.append(f"- `{p.name}`: {p.stat().st_size:,} bytes; SHA256 `{digest}`.")
    expected = "d8e41cf7bfe16dc1b9565a9ba50b3853bd9f3992eb9c2d1eff7bd367bc403817"
    assert hashlib.sha256((ART / "champion_v0.onnx").read_bytes()).hexdigest() == expected
    assert hashlib.sha256((ROOT / "model.onnx").read_bytes()).hexdigest() == expected
    assert hashlib.sha256((ROOT / "level-3/model.onnx").read_bytes()).hexdigest() == expected
    total = (
        sum(v["v0"]["games"] for v in raw.values())
        + sum(v["games"] for row in matrix.values() for v in row.values())
        + hn
    )
    total += sum(json.loads(p.read_text())["games"] for p in OUT.glob("*_extension.json"))
    lines += [
        "",
        f"Total new strength-evaluation games: **{total}**, plus {len(runtime)} CPU-probe games. "
        "Raw per-game outcomes: `promotion/results.json`, `promotion/*_extension.json`, "
        "`promotion/payoff_matrix.json`. Source hashes and complete search configuration: "
        "`promotion/diagnostics.json`. Run scripts: `promotion_arena.py`, "
        "`promotion_extension.py`, `promotion_diagnostics.py`, `promotion_report.py`.",
        "",
        decision,
    ]
    (ART / "PROMOTION_DECISION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(decision)


if __name__ == "__main__":
    main()
