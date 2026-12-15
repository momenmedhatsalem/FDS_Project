"""Generate Track A comparison plots, CVPR LaTeX tables, and result.json from completed runs."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

CANONICAL_TARGET_CE = 3.0082439556717873


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    if not path.exists():
        return records
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if path.exists():
        return json.loads(path.read_text())
    return None


def summarize_run(run_dir: Path, label: str, rate_usd_hr: float = 0.214) -> dict[str, Any]:
    records = load_jsonl(run_dir / "metrics.jsonl")
    start = next((r for r in records if r.get("event") == "start"), {})
    complete = next((r for r in reversed(records) if r.get("event") == "complete"), None)
    train_rows = [r for r in records if r.get("event") == "train"]
    val_rows = [r for r in records if r.get("event") == "validation"]

    val_json = (
        load_json_if_exists(run_dir / "validation_frozen_b20.json")
        or load_json_if_exists(run_dir / "validation.json")
    )
    eval_json = load_json_if_exists(run_dir / "evaluation.json")

    inv = start.get("parameter_inventory") or {}
    params = inv.get("unique_total_during_training")
    if params is None:
        ref = load_json_if_exists(run_dir / "reference.json")
        params = ref.get("parameters") if ref else 146_496_016

    trainer_final_ce = val_rows[-1]["loss"] if val_rows else None
    frozen_ce = val_json["loss"] if val_json else trainer_final_ce
    ppl = math.exp(frozen_ce) if frozen_ce is not None else None
    tokens = (
        val_json["training_tokens"]
        if val_json and "training_tokens" in val_json
        else (complete["tokens"] if complete else (val_rows[-1]["tokens"] if val_rows else 0))
    )

    wall_s = None
    if start.get("time_unix") and complete and complete.get("time_unix"):
        wall_s = float(complete["time_unix"]) - float(start["time_unix"])
    elif (run_dir / "timing.json").exists():
        wall_s = float(json.loads((run_dir / "timing.json").read_text()).get("metric_training_wall_seconds", 0.0))

    avg_tok_s = (
        sum(r["tokens_per_second"] for r in train_rows[2:]) / max(1, len(train_rows[2:]))
        if len(train_rows) > 2
        else None
    )

    benchmarks = {}
    if eval_json and "results" in eval_json:
        res = eval_json["results"]
        for task, key, se_key in (
            ("hellaswag", "acc_norm,none", "acc_norm_stderr,none"),
            ("piqa", "acc,none", "acc_stderr,none"),
            ("arc_easy", "acc,none", "acc_stderr,none"),
            ("arc_challenge", "acc_norm,none", "acc_norm_stderr,none"),
        ):
            if task in res:
                benchmarks[task] = (
                    100.0 * float(res[task][key]),
                    100.0 * float(res[task].get(se_key, 0.0)),
                )

    return {
        "label": label,
        "run_dir": str(run_dir),
        "params": int(params),
        "tokens": int(tokens),
        "trainer_final_ce": trainer_final_ce,
        "frozen_ce": frozen_ce,
        "perplexity": ppl,
        "ce_delta_trainer_eval": (
            abs(trainer_final_ce - frozen_ce)
            if trainer_final_ce is not None and frozen_ce is not None
            else None
        ),
        "wall_hours": (wall_s / 3600.0) if wall_s is not None else None,
        "cost_usd": (wall_s / 3600.0 * rate_usd_hr) if wall_s is not None else None,
        "avg_tok_s": avg_tok_s,
        "benchmarks": benchmarks,
        "checkpoint_sha256": val_json.get("checkpoint_sha256") if val_json else None,
        "train_rows": train_rows,
        "val_rows": val_rows,
        "start": start,
    }


def plot_val_ce_overlay(runs: list[dict[str, Any]], out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.2), layout="constrained")
    styles = {
        "Control (Baseline)": dict(color="#1f77b4", linestyle="-", linewidth=1.8),
        "Candidate (Bigram-PLE)": dict(color="#d62728", linestyle="-", linewidth=2.0),
        "Ablation (Unigram-Hash)": dict(color="#2ca02c", linestyle="--", linewidth=1.7),
        "Canonical Ref (3B)": dict(color="#7f7f7f", linestyle=":", linewidth=1.3),
    }

    for run in runs:
        rows = run["val_rows"]
        if not rows:
            continue
        xs = [r["tokens"] / 1e9 for r in rows]
        ys = [r["loss"] for r in rows]
        st = styles.get(run["label"], dict(linewidth=1.5))
        ce_txt = f" ({run['frozen_ce']:.4f})" if run["frozen_ce"] is not None else ""
        ax.plot(xs, ys, label=f"{run['label']}{ce_txt}", **st)

    ax.axhline(CANONICAL_TARGET_CE, color="#444444", linestyle=":", linewidth=1.0, alpha=0.8)
    for boundary, lbl in ((1.5, "1.5B: L3 mix"), (2.1, "2.1B: Cooldown + full softmax")):
        ax.axvline(boundary, color="gray", linestyle="--", alpha=0.55, linewidth=0.9)
        ax.text(boundary + 0.02, 0.97, lbl, transform=ax.get_xaxis_transform(),
                va="top", ha="left", fontsize=7.5, color="#444444")

    ax.set_xlabel("Consumed predicted tokens (billions)")
    ax.set_ylabel("Frozen full-vocab validation CE (nats)")
    ax.set_title("Track A Equal-Token Validation Cross-Entropy (2.9999B tokens)")
    ax.set_xlim(0.0, 3.05)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")

    # Zoomed inset over cooldown (2.0B -> 3.0B) when data reaches > 2.0B.
    has_late = any(r["tokens"] >= 2.0e9 for run in runs for r in run["val_rows"])
    if has_late:
        axins = inset_axes(ax, width="42%", height="40%", loc="center right", borderpad=1.6)
        for run in runs:
            late = [r for r in run["val_rows"] if r["tokens"] >= 2.0e9]
            if not late:
                continue
            st = styles.get(run["label"], dict(linewidth=1.3))
            axins.plot([r["tokens"] / 1e9 for r in late], [r["loss"] for r in late], **st)
        axins.axvline(2.1, color="gray", linestyle="--", alpha=0.5, linewidth=0.8)
        axins.set_xlim(2.0, 3.02)
        axins.tick_params(labelsize=7)
        axins.grid(alpha=0.25)
        axins.set_title("Zoom: 2.0B–3.0B", fontsize=7.5)

    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"val_ce_overlay.{ext}", dpi=200)
    plt.close(fig)


def plot_train_objectives_split(runs: list[dict[str, Any]], out_dir: Path) -> None:
    regimes = [(10_240, "Sampled Softmax (P=10,240)"),
               (14_336, "Sampled Softmax (P=14,336)"),
               (32_768, "Full Vocabulary (32,768)")]
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.5), layout="constrained")
    for ax, (width, title) in zip(axes, regimes):
        for run in runs:
            rows = [r for r in run["train_rows"] if r.get("candidate_max") == width]
            if not rows:
                continue
            ax.plot([r["tokens"] / 1e9 for r in rows], [r["loss"] for r in rows],
                    linewidth=1.1, alpha=0.85, label=run["label"])
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Tokens (B)", fontsize=8)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Training CE (regime-specific)")
    axes[0].legend(fontsize=7.5)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"train_objectives_split.{ext}", dpi=200)
    plt.close(fig)


def format_tables(runs: list[dict[str, Any]], out_dir: Path) -> None:
    ctrl = next((r for r in runs if r["label"].startswith("Control")), runs[0])
    ctrl_ce = ctrl["frozen_ce"]

    md_lines = [
        "| Arm | Params | Tokens | Frozen CE ↓ | ΔCE vs Ctrl | PPL ↓ | HellaSwag | PIQA | ARC-E | ARC-C | tok/s | GPU-h | Est. USD |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Arm & Params & Val CE $\downarrow$ & $\Delta$CE & HS & PIQA & ARC-E & ARC-C \\",
        r"\midrule",
    ]

    for r in runs:
        ce = r["frozen_ce"]
        delta = (ce - ctrl_ce) if (ce is not None and ctrl_ce is not None) else None
        b = r["benchmarks"]
        def _fmt_b(k):
            return f"{b[k][0]:.2f}±{b[k][1]:.2f}" if k in b else "—"
        def _fmt_b_tex(k):
            return f"{b[k][0]:.2f}" if k in b else "--"

        md_lines.append(
            f"| {r['label']} | {r['params']:,} | {r['tokens']:,} | "
            f"{ce:.6f} | {f'{delta:+.6f}' if delta is not None else '—'} | "
            f"{r['perplexity']:.3f} | {_fmt_b('hellaswag')} | {_fmt_b('piqa')} | "
            f"{_fmt_b('arc_easy')} | {_fmt_b('arc_challenge')} | "
            f"{f'{r['avg_tok_s']:,.0f}' if r['avg_tok_s'] else '—'} | "
            f"{f'{r['wall_hours']:.2f}' if r['wall_hours'] else '—'} | "
            f"{f'${r['cost_usd']:.2f}' if r['cost_usd'] else '—'} |"
        )
        tex_lines.append(
            f"{r['label']} & {r['params']/1e6:.2f}M & {ce:.4f} & "
            f"{f'{delta:+.4f}' if delta is not None else '--'} & "
            f"{_fmt_b_tex('hellaswag')} & {_fmt_b_tex('piqa')} & "
            f"{_fmt_b_tex('arc_easy')} & {_fmt_b_tex('arc_challenge')} \\\\"
        )

    tex_lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Track A equal-token (2,999,910,400 tokens, seed 1337) comparison on frozen 128$\times$2048 L2 validation CE and zero-shot benchmarks (\%).}",
        r"\label{tab:track_a_results}",
        r"\end{table}",
    ]

    (out_dir / "summary_metrics.md").write_text("\n".join(md_lines) + "\n")
    (out_dir / "summary_metrics.tex").write_text("\n".join(tex_lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--control-dir", type=Path, required=True)
    p.add_argument("--candidate-dir", type=Path, required=True)
    p.add_argument("--ablation-dir", type=Path, required=True)
    p.add_argument("--canonical-dir", type=Path, default=Path("baselines/3b"))
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--rate-usd-hr", type=float, default=0.214)
    args = p.parse_args()

    fig_dir = args.out_dir / "figures"
    tab_dir = args.out_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    runs = [
        summarize_run(args.control_dir, "Control (Baseline)", args.rate_usd_hr),
        summarize_run(args.candidate_dir, "Candidate (Bigram-PLE)", args.rate_usd_hr),
        summarize_run(args.ablation_dir, "Ablation (Unigram-Hash)", args.rate_usd_hr),
    ]
    if args.canonical_dir.exists():
        runs.append(summarize_run(args.canonical_dir, "Canonical Ref (3B)", args.rate_usd_hr))

    plot_val_ce_overlay(runs, fig_dir)
    plot_train_objectives_split(runs, fig_dir)
    format_tables(runs, tab_dir)
    print((tab_dir / "summary_metrics.md").read_text())
    print(f"Wrote figures to {fig_dir} and tables to {tab_dir}")


if __name__ == "__main__":
    main()
