#!/usr/bin/env python3
"""Automated performance, numerical divergence, and confound report generator.

Produces a unified, provenance-tagged Markdown + JSON report combining:
1. Configuration parity & confound audit (`config_validator.py`)
2. Open-loop dynamics divergence & IVF sealed verification (`analyze_divergence.py`)
3. Historical stock-config performance & learning analysis (explicitly tagged
   `confounded-historical` whenever startup DR differs)
4. Optional matched-config live GPU rerun results (strictly separated and validated
   with `config_validator.py` before reporting)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import ivf

from analyze_divergence import (
    DEFAULT_PILLAR1_DIR,
    DEFAULT_STRENGTHEN_DIR,
    analyze_pillar1_trajectories,
    analyze_training_and_probes,
    run_ivf_trajectory_validation,
)
from config_validator import BENCH_DIR, DEFAULT_PARAMS_DIR, validate_config_pair


def build_report_data(
    *,
    pillar1_dir: Path = DEFAULT_PILLAR1_DIR,
    historical_dir: Path = DEFAULT_STRENGTHEN_DIR,
    historical_params_dir: Path = DEFAULT_PARAMS_DIR,
    matched_dir: Path | None = None,
    matched_params_dir: Path | None = None,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Collect all validated quantitative metrics with strict provenance separation."""
    historical_parity = validate_config_pair(
        historical_params_dir,
        manifest_path=historical_dir / "manifest10.csv"
        if (historical_dir / "manifest10.csv").exists()
        else None,
        preset_name="historical_stock",
    )
    historical_perf = analyze_training_and_probes(
        historical_dir,
        historical_params_dir,
        results_csv_name="results10.csv",
        manifest_csv_name="manifest10.csv",
        n_boot=n_boot,
    )
    trajectory = analyze_pillar1_trajectories(pillar1_dir)
    ivf_val = run_ivf_trajectory_validation(pillar1_dir)

    matched_section: dict[str, Any] | None = None
    if matched_dir is not None and matched_dir.exists():
        m_params = matched_params_dir if matched_params_dir is not None else (matched_dir / "params")
        m_manifest = matched_dir / "manifest_matched.csv"
        m_parity = validate_config_pair(
            m_params,
            manifest_path=m_manifest if m_manifest.exists() else None,
            preset_name="matched_without_dr",
        )
        m_perf = analyze_training_and_probes(
            matched_dir,
            m_params,
            results_csv_name="results_matched.csv",
            manifest_csv_name="manifest_matched.csv",
            n_boot=n_boot,
        )
        matched_section = {
            "provenance_tag": "matched-live-gpu" if m_parity["publication_safe"] else "confounded-unverified",
            "config_parity": m_parity,
            "performance_and_learning": m_perf,
        }

    return {
        "schema_version": 1,
        "ivf_version": ivf.__version__,
        "historical_stock_run": {
            "provenance_tag": "confounded-historical"
            if not historical_parity["publication_safe"]
            else "matched-config-verified",
            "config_parity": historical_parity,
            "performance_and_learning": historical_perf,
        },
        "matched_live_gpu_run": matched_section,
        "pillar1_openloop_divergence": trajectory,
        "ivf_trajectory_validation": ivf_val,
    }


def _fmt_ci(ci: list[float], digits: int = 2) -> str:
    return f"[{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]"


def render_report_markdown(data: dict[str, Any]) -> str:
    hist = data["historical_stock_run"]
    hist_parity = hist["config_parity"]
    hist_perf = hist["performance_and_learning"]
    traj = data["pillar1_openloop_divergence"]
    ivf_v = data["ivf_trajectory_validation"]

    lines: list[str] = [
        "# PhysX vs Newton Automated Verification, Divergence & Performance Report",
        "",
        f"- **Verification engine**: `ivf` `{data['ivf_version']}` (external pinned dependency)",
        f"- **Historical stock run provenance**: `{hist['provenance_tag']}` (`publication_safe={hist_parity['publication_safe']}`)",
        f"- **Matched live GPU rerun**: `{data['matched_live_gpu_run']['provenance_tag'] if data['matched_live_gpu_run'] else 'not present in this report invocation'}`",
        "",
        "---",
        "",
        "## 1. Configuration Parity & Confound Gate (Historical Stock Arms)",
        "",
    ]
    if not hist_parity["publication_safe"]:
        lines.extend(
            [
                "> **CONFOUNDED-HISTORICAL**: The committed stock-config learning run fails closed under "
                f"`config_validator.py` (IVF verdict `{hist_parity['ivf_contract']['verdict']}`). "
                "The PhysX arm enables startup mass and rigid-body material randomization that the Newton arm lacks. "
                "Historical stock reward numbers describe the two arms *as configured*, not a backend-only delta.",
                "",
            ]
        )

    lines.extend(
        [
            "| Control | Status | Detail |",
            "|---|---|---|",
        ]
    )
    for chk in hist_parity["parity_checks"]:
        lines.append(f"| `{chk['control']}` | **{'PASS' if chk['passed'] else 'FAIL'}** | {chk['detail']} |")

    lines.extend(["", "### Blocking Confounds Detected", ""])
    if hist_parity["blocking_differences"]:
        for d in hist_parity["blocking_differences"]:
            lines.append(f"- `{d['path']}` (`{d['classification']}`): {d['rationale']}")
    else:
        lines.append("- None.")

    # Section 2: Matched live GPU rerun (if present)
    if data["matched_live_gpu_run"] is not None:
        m_sec = data["matched_live_gpu_run"]
        m_par = m_sec["config_parity"]
        m_tr = m_sec["performance_and_learning"].get("training", {})
        lines.extend(
            [
                "",
                "---",
                "",
                "## 2. Matched-Config Live GPU Rerun (`matched_without_dr`)",
                "",
                f"- **Provenance**: `{m_sec['provenance_tag']}`",
                f"- **Config parity verdict**: `{m_par['ivf_contract']['verdict']}` (`publication_safe={m_par['publication_safe']}`, `dr_profile={m_par['dr_profile']}`, blocking diffs: `{len(m_par['blocking_differences'])}`)",
                f"- **Parity contract SHA-256**: `{m_par['digests']['parity_contract_sha256']}`",
                "",
            ]
        )
        if m_tr:
            mp, mn = m_tr["physx"], m_tr["newton"]
            mpaired = m_tr["paired_comparisons_physx_minus_newton"]
            mratio = m_tr["throughput_speedup_newton_over_physx"]
            lines.extend(
                [
                    f"Seeds: `{m_tr['common_seeds']}` (n={len(m_tr['common_seeds'])} matched seeds/backend, 2048 envs, 300 iterations, startup mass & material DR disabled on both arms).",
                    "",
                    "| Metric | PhysX (matched no-DR) | Newton (matched no-DR) | Paired Effect / Ratio |",
                    "|---|---|---|---|",
                    (
                        f"| Final reward @300 iters, IQM [95% CI] | "
                        f"{mp['final_reward']['iqm']:.2f} {_fmt_ci(mp['final_reward']['iqm_ci95'])} | "
                        f"{mn['final_reward']['iqm']:.2f} {_fmt_ci(mn['final_reward']['iqm_ci95'])} | "
                        f"Δ={mpaired['final_reward']['mean_paired_diff']:+.2f} {_fmt_ci(mpaired['final_reward']['mean_paired_diff_ci95'])}, "
                        f"d_z={mpaired['final_reward']['cohens_dz']:.2f}, Cliff's δ={mpaired['final_reward']['cliffs_delta']:+.2f} |"
                    ),
                    (
                        f"| Final reward, mean ± std | "
                        f"{mp['final_reward']['mean']:.2f} ± {mp['final_reward']['std']:.2f} | "
                        f"{mn['final_reward']['mean']:.2f} ± {mn['final_reward']['std']:.2f} | "
                        f"W₁={mpaired['final_reward']['wasserstein_1']:.2f}, KS={mpaired['final_reward']['ks_2samp']['statistic']:.2f} |"
                    ),
                    (
                        f"| Training FPS, IQM [95% CI] | "
                        f"{mp['train_fps']['iqm']:,.0f} [{mp['train_fps']['iqm_ci95'][0]:,.0f}, {mp['train_fps']['iqm_ci95'][1]:,.0f}] | "
                        f"{mn['train_fps']['iqm']:,.0f} [{mn['train_fps']['iqm_ci95'][0]:,.0f}, {mn['train_fps']['iqm_ci95'][1]:,.0f}] | "
                        f"**{mratio['iqm_ratio']:.2f}x** {_fmt_ci(mratio['iqm_ratio_ci95'])} |"
                    ),
                    (
                        f"| Mean iter time (ms/iter), IQM [95% CI] | "
                        f"{mp['iter_time_ms']['iqm']:.1f} {_fmt_ci(mp['iter_time_ms']['iqm_ci95'], 1)} | "
                        f"{mn['iter_time_ms']['iqm']:.1f} {_fmt_ci(mn['iter_time_ms']['iqm_ci95'], 1)} | "
                        f"Δ={mpaired['iter_time_ms']['mean_paired_diff']:+.1f} ms |"
                    ),
                ]
            )
            if (
                mp.get("proc_vram_peak_mean_mib") is not None
                and mn.get("proc_vram_peak_mean_mib") is not None
            ):
                lines.append(
                    f"| Per-process VRAM peak mean (MiB, stock buffers) | "
                    f"{mp['proc_vram_peak_mean_mib']:.0f} | {mn['proc_vram_peak_mean_mib']:.0f} | "
                    f"{mp['proc_vram_peak_mean_mib'] / mn['proc_vram_peak_mean_mib']:.2f}x smaller on Newton |"
                )

    # Section 3: Open-loop Numerical Divergence & IVF Validation
    sigs = traj["signals"]
    cross = traj["threshold_crossings_s"]
    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Open-Loop Numerical Divergence & IVF Evidence Seal (Pillar 1)",
            "",
            f"- **Horizon**: `{traj['horizon_steps']}` steps (`{traj['horizon_s']:.2f}` s at `dt={traj['control_dt_s']}` s; settle phase `0..{traj['settle_steps']}`)",
            f"- **IVF Validation Verdict**: `{ivf_v['verdict']}` (exit `{ivf_v['exit_code']}`; validity `{ivf_v['validity']['passed']}/{ivf_v['validity']['total']}` passed, `{ivf_v['validity']['failed']}` failed, `{ivf_v['validity']['unverifiable']}` explicitly unverifiable)",
            f"- **IVF Integrity Seal**: `verified={ivf_v['seal_verified']}` (`{ivf_v['seal_verified_file_count']}` checksummed files)",
            f"- **Threshold crossings**: `>5 cm` base pos at `{cross['root_pos_gt_5cm']}` s, `>5°` base ori at `{cross['root_ori_gt_5deg']}` s, `>0.05 rad` joint L∞ at `{cross['joint_pos_linf_gt_0p05rad']}` s",
            "",
            "| Signal | L2 Mean | L2 Max | L∞ Settle Max | L∞ Max | 1-Wasserstein | KS D (p-val) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for label, key in (
        ("Base position (m)", "root_pos_m"),
        ("Joint position (rad)", "joint_pos_rad"),
        ("Joint velocity (rad/s)", "joint_vel_rad_s"),
        ("Foot contact force (N)", "foot_force_n"),
    ):
        s = sigs[key]
        lines.append(
            f"| {label} | {s['l2_mean']:.4f} | {s['l2_max']:.4f} | {s['linf_settle_max']:.4f} | "
            f"{s['linf_max']:.4f} | {s['wasserstein_1']:.4f} | "
            f"{s['ks_2samp']['statistic']:.3f} ({s['ks_2samp']['p_value_asymptotic']:.2e}) |"
        )

    ori = sigs["root_orientation"]
    lines.extend(
        [
            "",
            f"- **Base orientation geodesic error**: settle-end `{ori['geodesic_deg_settle_end']:.2f}°`, "
            f"final `{ori['geodesic_deg_final']:.2f}°`, max `{ori['geodesic_deg_max']:.2f}°` (`{ori['geodesic_rad_max']:.4f}` rad).",
            f"- **Worst joint by RMSE**: `{traj['worst_joint']}` (`{traj['per_joint_pos_rmse_rad'][traj['worst_joint']]:.4f}` rad).",
            "",
            "### IVF Oracles",
            "",
            "| Oracle | Status | Summary |",
            "|---|---|---|",
        ]
    )
    for o in ivf_v["oracles"]:
        lines.append(f"| `{o['name']}` | **{o['status']}** | {o['summary']} |")

    # Section 4: Historical Stock Performance & Confounded Learning Record
    h_tr = hist_perf.get("training", {})
    if h_tr:
        hp, hn = h_tr["physx"], h_tr["newton"]
        hpaired = h_tr["paired_comparisons_physx_minus_newton"]
        hratio = h_tr["throughput_speedup_newton_over_physx"]
        lines.extend(
            [
                "",
                "---",
                "",
                f"## 4. Historical Stock-Config Suite (`{hist['provenance_tag']}`, n={len(h_tr['common_seeds'])} seeds)",
                "",
                "| Metric | PhysX (stock, with startup DR) | Newton (stock, no startup DR) | Paired Effect / Ratio |",
                "|---|---|---|---|",
                (
                    f"| Final reward @300 iters, IQM [95% CI] *(confounded)* | "
                    f"{hp['final_reward']['iqm']:.2f} {_fmt_ci(hp['final_reward']['iqm_ci95'])} | "
                    f"{hn['final_reward']['iqm']:.2f} {_fmt_ci(hn['final_reward']['iqm_ci95'])} | "
                    f"Δ={hpaired['final_reward']['mean_paired_diff']:+.2f} {_fmt_ci(hpaired['final_reward']['mean_paired_diff_ci95'])}, "
                    f"d_z={hpaired['final_reward']['cohens_dz']:.2f}, Cliff's δ={hpaired['final_reward']['cliffs_delta']:+.2f} |"
                ),
                (
                    f"| Training FPS, IQM [95% CI] | "
                    f"{hp['train_fps']['iqm']:,.0f} [{hp['train_fps']['iqm_ci95'][0]:,.0f}, {hp['train_fps']['iqm_ci95'][1]:,.0f}] | "
                    f"{hn['train_fps']['iqm']:,.0f} [{hn['train_fps']['iqm_ci95'][0]:,.0f}, {hn['train_fps']['iqm_ci95'][1]:,.0f}] | "
                    f"**{hratio['iqm_ratio']:.2f}x** {_fmt_ci(hratio['iqm_ratio_ci95'])} |"
                ),
                (
                    f"| Mean iter time (ms/iter), IQM [95% CI] | "
                    f"{hp['iter_time_ms']['iqm']:.1f} {_fmt_ci(hp['iter_time_ms']['iqm_ci95'], 1)} | "
                    f"{hn['iter_time_ms']['iqm']:.1f} {_fmt_ci(hn['iter_time_ms']['iqm_ci95'], 1)} | "
                    f"Δ={hpaired['iter_time_ms']['mean_paired_diff']:+.1f} ms |"
                ),
            ]
        )

    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pillar1-dir", type=Path, default=DEFAULT_PILLAR1_DIR)
    parser.add_argument("--historical-dir", type=Path, default=DEFAULT_STRENGTHEN_DIR)
    parser.add_argument("--historical-params-dir", type=Path, default=DEFAULT_PARAMS_DIR)
    parser.add_argument("--matched-dir", type=Path, default=None)
    parser.add_argument("--matched-params-dir", type=Path, default=None)
    parser.add_argument(
        "--out-md", type=Path, default=BENCH_DIR / "results" / "strengthen" / "automated_report.md"
    )
    parser.add_argument(
        "--out-json", type=Path, default=BENCH_DIR / "results" / "strengthen" / "automated_report.json"
    )
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args(argv)

    data = build_report_data(
        pillar1_dir=args.pillar1_dir,
        historical_dir=args.historical_dir,
        historical_params_dir=args.historical_params_dir,
        matched_dir=args.matched_dir,
        matched_params_dir=args.matched_params_dir,
        n_boot=args.n_boot,
    )
    md = render_report_markdown(data)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md, encoding="utf-8")

    print(f"[REPORT] wrote {args.out_md}")
    print(f"[REPORT] wrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
