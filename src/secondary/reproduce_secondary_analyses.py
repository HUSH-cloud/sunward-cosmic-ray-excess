"""从无 KIEL2 的 17 站派生观测，复算短时预报、暴后关联及次日磁暴主要终点。

目录
----
stage_inputs  检查观测、站表与模型输入，并在临时工作目录接上原分析的相对路径。
run_analysis  复算所选分析；沿用训练/检验时段、窗口、样本量和 27 天块自助设置。
main          解析命令行，保存报告到指定目录，退出时清理临时文件。

运行示例（从工作包根目录运行）
----
python src/secondary/reproduce_secondary_analyses.py --data data --output 重算结果 --analysis all
输入分别在 data/primary 和 data/secondary。可通过 --analysis 仅重算其中一个实验。
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def stage_inputs(data, workspace, *, rebuild_muon=False):
    """输入数据根目录和一个空的临时工作目录，输出各原始模块需要的代码与数据路径。rebuild_muon=True 表示从观测重新计算缪子产品。"""
    source = workspace / "src"
    source.mkdir()
    for script in Path(__file__).resolve().parent.glob("*.py"):
        shutil.copy2(script, source / script.name)
    primary = data / "primary"
    extra = data / "secondary"
    hourly = workspace / "data/proc_clean_network"
    common = workspace / "data/proc"
    results = workspace / "results_clean_network"
    for path in [hourly, common, results]:
        path.mkdir(parents=True)
    stations = json.loads((extra / "network.json").read_text())["stations"]
    assert (
        len(stations) == 17 and "KIEL2" not in stations and "KIEL" not in stations
    ), "需要去除 Kiel 台站的 17 站观测。"
    inputs = {
        primary / "neutron_monitor_anisotropy_hourly.parquet": hourly,
        primary / "omni_hourly_2001_2026.parquet": hourly,
        primary / "merged_interplanetary_disturbance_arrivals.csv": hourly,
        primary / "stream_interfaces.csv": hourly,
        extra / "neutron_monitor_detrended_anomalies_hourly.parquet": hourly,
        extra / "omni_imf_hourly.parquet": common,
        extra / "instrument.json": results,
        extra / "network.json": results,
    }
    if not rebuild_muon:
        inputs[primary / "muon_sunward_and_antisunward_contrasts_hourly.parquet"] = (
            hourly
        )
        inputs[extra / "muon_anisotropy_and_field_aligned_contrasts_hourly.parquet"] = (
            hourly
        )
        selected = extra / "selected_muon_features.json"
        (results / "sunward_muon_contrast_results.json").symlink_to(
            selected.resolve(strict=True)
        )
    for original, destination in inputs.items():
        if not original.is_file():
            raise FileNotFoundError(f"模型缺少输入文件：{original}")
        (destination / original.name).symlink_to(original.resolve())
    return source, results


def run_analysis(analysis, source, results, output):
    """输入实验名、临时代码目录、中间结果目录、交付目录；输出该实验的独立 JSON 文件。"""
    sys.path.insert(0, str(source))
    from blockwise_forecast_intervals import forecast_intervals

    if analysis == "short":
        import forecast_short_lead_events as forecast

        forecast.paired_bootstrap = forecast_intervals
        for kind, configs in forecast.CONFIGS.items():
            forecast.CONFIGS[kind] = [window for window in configs if window[1] == 12]
        sys.argv = [
            str(source / "forecast_short_lead_events.py"),
            "arrival",
            "icme_strict",
            "storm",
        ]
        forecast.main()
        files = [
            f"short_lead_forecast_{name}.json"
            for name in ["arrival", "icme_strict", "storm"]
        ]
    elif analysis == "after":
        import analysis_core as core
        import analyze_forbush_decreases_and_storm_strength as physics

        hourly = core.load_hourly()
        arrivals, _, all_times = core.load_disturbances()
        pairs, _ = core.build_pairs(
            core.prepare_arrays(hourly),
            arrivals["time"],
            all_times,
            seed=1,
            isolation_days=5,
            fixed_across_guards=True,
            quiet_min_dst=-50.0,
            guards=core.GUARDS,
        )
        pairs.to_csv(results / "pairs_iso5_shock.csv", index=False)
        physics.main()
        files = ["intensity_physics.json"]
    else:
        subprocess.run(
            [
                sys.executable,
                str(source / "compute_day_ahead_storm_auc.py"),
                "--analysis-src",
                str(source),
                "--output",
                str(results / "day_ahead_storm_forecast.json"),
            ],
            check=True,
        )
        files = ["day_ahead_storm_forecast.json"]
    for name in files:
        shutil.copy2(results / name, output / name)


def main():
    """命令行只接受本研究的三种次级检验。输出目录可选为任意独立目录。"""
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument(
        "--data", type=Path, required=True, help="包含主研究和次要检验的本地数据目录"
    )
    cli.add_argument("--output", type=Path, required=True, help="重算产物保存位置")
    cli.add_argument(
        "--analysis",
        choices=["all", "short", "after", "day-ahead"],
        default="all",
    )
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ["NETWORK_CONFIG"] = "clean_network"
    with tempfile.TemporaryDirectory(prefix="muon-forecast-check-") as temporary:
        source, results = stage_inputs(args.data, Path(temporary))
        analyses = (
            ["short", "after", "day-ahead"]
            if args.analysis == "all"
            else [args.analysis]
        )
        for analysis in analyses:
            run_analysis(analysis, source, results, args.output)


if __name__ == "__main__":
    main()
