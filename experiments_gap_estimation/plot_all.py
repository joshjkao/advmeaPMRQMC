import os
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def extract_k(name: str) -> int:
    match = re.match(r"^ratio_k(\d+)$", str(name))
    return int(match.group(1)) if match else -1


def get_target_gs(ratios: pd.DataFrame) -> tuple[float | None, str]:
    """Return actual_gs at gamma == 1 (highest beta) as the theoretical target."""
    valid = ratios.dropna(subset=["actual_gs"])
    if valid.empty:
        return None, ""

    g1 = valid[np.isclose(valid["gamma"], 1.0, atol=1e-6)]
    if not g1.empty:
        row = g1.loc[g1["beta"].idxmax()]
        return float(row["actual_gs"]), r"Target $\Delta(\beta\to\infty, \gamma=1)$"

    # Fallback if gamma=1 is not present in this trial
    row = valid.sort_values(["gamma", "beta"], ascending=[False, False]).iloc[0]
    return float(row["actual_gs"]), rf"Target $\Delta(\gamma={row['gamma']:.3g})$"


def plot_trial_convergence(trial_row: pd.Series, out_dir: Path) -> str:
    val_path = trial_row.get("validation_file")
    trial_name = str(trial_row.get("name", f"trial_{trial_row.name}"))

    if pd.isna(val_path) or not os.path.exists(str(val_path)):
        return f"SKIP (missing validation_file): {trial_name}"

    try:
        df = pd.read_csv(val_path, index_col=0)
    except Exception as exc:
        return f"SKIP (read error: {exc}): {trial_name}"

    if df.empty or "name" not in df.columns:
        return f"SKIP (empty/invalid validation.csv): {trial_name}"

    ratios = df[df["name"].astype(str).str.match(r"^ratio_k\d+$")].copy()
    if ratios.empty:
        return f"SKIP (no ratio_k* rows): {trial_name}"

    ratios["k"] = ratios["name"].apply(extract_k)
    ratios = ratios.sort_values(["k", "beta"])
    ks = sorted(ratios["k"].unique())

    target_gs, target_label = get_target_gs(ratios)

    # Unique (beta, gamma) ladder for secondary axis and local actual_gs
    ladder = (
        ratios[["slot", "beta", "gamma", "actual_gs"]]
        .drop_duplicates(subset=["slot"])
        .sort_values("beta")
    )

    fig, (ax_val, ax_rel, ax_z) = plt.subplots(
        3,
        1,
        figsize=(9.5, 9.5),
        sharex=True,
        gridspec_kw={"height_ratios": [2.4, 1.4, 1.0], "hspace": 0.12},
    )

    cmap = plt.get_cmap("tab10")

    for idx, k in enumerate(ks):
        sub = ratios[ratios["k"] == k].sort_values("beta")
        color = cmap(idx % 10)
        label = f"ratio_k{k}"

        # Panel 1: QMC mean +/- stdev and exact finite-(beta, gamma) curve
        ax_val.errorbar(
            sub["beta"],
            sub["mean"],
            yerr=sub["stdev"],
            fmt="o",
            ms=5,
            capsize=2.5,
            color=color,
            label=label,
            zorder=3,
        )
        if sub["exact"].notna().any():
            ax_val.plot(
                sub["beta"],
                sub["exact"],
                linestyle="-",
                linewidth=1.4,
                alpha=0.75,
                color=color,
                zorder=2,
            )

        # Panel 2: Relative distance to target_gs
        if target_gs is not None and target_gs != 0:
            rel_qmc = np.abs(sub["mean"] - target_gs) / abs(target_gs)
            ax_rel.plot(
                sub["beta"],
                rel_qmc,
                marker="o",
                ms=4.5,
                linestyle="-",
                linewidth=1.2,
                color=color,
                label=label,
            )

        # Panel 3: QMC z-score vs exact
        if sub["zscore"].notna().any():
            ax_z.plot(
                sub["beta"],
                sub["zscore"],
                marker="o",
                ms=4.5,
                linestyle="--",
                linewidth=1.0,
                alpha=0.85,
                color=color,
            )

    # Reference lines on Panel 1
    if target_gs is not None:
        ax_val.axhline(
            target_gs,
            color="black",
            linestyle="--",
            linewidth=1.4,
            label=f"{target_label} = {target_gs:.4g}",
            zorder=4,
        )
    if ladder["actual_gs"].notna().any():
        ax_val.plot(
            ladder["beta"],
            ladder["actual_gs"],
            color="0.45",
            linestyle=":",
            linewidth=1.3,
            marker="x",
            ms=4,
            label=r"Local $\Delta_{\mathrm{gs}}(\gamma)$",
            zorder=1,
        )

    # Panel 1 formatting
    ax_val.set_xscale("log")
    ax_val.set_yscale("log")
    ax_val.set_ylabel("Integrated moment ratio (log)")
    ax_val.grid(True, which="both", linestyle=":", alpha=0.45)
    ax_val.legend(loc="best", fontsize=8.5, ncol=2, framealpha=0.9)

    # Top twin x-axis showing gamma at each replica's beta
    ax_gamma = ax_val.twiny()
    ax_gamma.set_xscale("log")
    ax_gamma.set_xlim(ax_val.get_xlim())
    # Thin out ticks if there are many temperatures
    tick_step = max(1, len(ladder) // 8)
    tick_rows = ladder.iloc[::tick_step]
    if ladder.iloc[-1]["slot"] not in tick_rows["slot"].values:
        tick_rows = pd.concat([tick_rows, ladder.iloc[[-1]]])
    ax_gamma.set_xticks(tick_rows["beta"].values)
    ax_gamma.set_xticklabels([f"{g:.2g}" for g in tick_rows["gamma"].values], fontsize=8)
    ax_gamma.set_xlabel(r"$\gamma$ along PT ladder", labelpad=6)

    # Panel 2 formatting
    ax_rel.set_yscale("log")
    ax_rel.set_ylabel(r"$|\mathrm{ratio}_k - \Delta_{\gamma=1}| / \Delta_{\gamma=1}$")
    ax_rel.grid(True, which="both", linestyle=":", alpha=0.45)

    # Panel 3 formatting
    z_vals = pd.to_numeric(ratios["zscore"], errors="coerce").to_numpy(dtype=float)
    finite_z = z_vals[np.isfinite(z_vals)]
    n_inf_z = int(np.isinf(z_vals).sum())

    if n_inf_z > 0:
        print(f"WARN ({n_inf_z} non-finite zscore(s)): {trial_name}")

    ax_z.axhline(0, color="black", linewidth=0.9)
    ax_z.axhspan(-1, 1, color="tab:green", alpha=0.10, label=r"$\pm 1\sigma$")
    ax_z.axhspan(-2, 2, color="tab:orange", alpha=0.07, label=r"$\pm 2\sigma$")
    z_max = max(3.0, float(np.max(np.abs(finite_z))) * 1.15) if finite_z.size > 0 else 3.0
    ax_z.set_ylim(-z_max, z_max)

    # Title with index metadata
    status = "complete" if pd.notna(trial_row.get("pt_speedup")) else "incomplete/no speedup"
    n_q = trial_row.get("n_qubits", "?")
    sched = trial_row.get("schedule_type", "?")
    n_t = trial_row.get("n_temperatures", "?")
    speedup = trial_row.get("pt_speedup")
    speedup_str = f"speedup={speedup:.3g}" if pd.notna(speedup) else status

    fig.suptitle(
        f"{trial_name}\n"
        f"N={n_q} | schedule={sched} | T={n_t} | {speedup_str}",
        fontsize=10.5,
        y=0.98,
    )

    safe_name = re.sub(r"[^\w.\-]+", "__", trial_name.strip("/"))
    out_path = out_dir / f"{safe_name}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return f"OK: {out_path}"


def main(index_csv: str, out_dir: str = "ratio_convergence_plots") -> None:
    index_df = pd.read_csv(index_csv, index_col=0)
    output_path = Path(out_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    for _, row in index_df.iterrows():
        status = plot_trial_convergence(row, output_path)
        print(status)


if __name__ == "__main__":
    main("/home/jjkao/research/gap-data/sk_pt/pt_sweep.csv", out_dir="ratio_convergence_plots")
