"""从 GMDN 通道观测和去除 KIEL2 的中子台网复算方向性结果、附录筛查及仪器稳健性。

目录
----
prepare_channels    从四站原始年表生成通道中间量，或直接读取已算中间量。
write_screen_table  导出附录 A1 所用的八个缪子候选与两个时段的评分。
run_tasks           按请求复算图 2、沿场假设、温度与几何等稳健性。
main                校验输入、建立独立工作区、复制本次生成的结果。

运行示例（从工作包根目录运行）
----
python src/secondary/reproduce_directional_event_analyses.py --data data --raw-gmdn /路径/逐站年表 --output 事件重算 --analysis all
完整运行使用 2006–2025 年四站各 20 个文本文件和本包 17 站派生观测。不得挑选年表。
--channel-inputs 指向既有的通道中间量目录，可跳过年表解码。温度注入仍需相应原年表。
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

from reproduce_secondary_analyses import stage_inputs


def prepare_channels(workspace, raw, channel_inputs, analysis, raw_hashes):
    """输入临时工作区、可选年表及通道中间量目录、检验名。raw_hashes 是本数据版本的原始年表 SHA-256 清单；输出通道文件到临时 data/proc。"""
    import process_gmdn_directional_channels as channels

    common = workspace / "data/proc"
    if channel_inputs is None:
        series_needed = ["Nagoya", "Hobart", "Kuwait", "SaoMartinho"]
    elif analysis in ("all", "injection"):
        # 此项从圣马蒂尼奥的原始年表重跑整段为 60 天的处理敏感性。
        series_needed = ["SaoMartinho"]
    else:
        series_needed = []
    if series_needed:
        if raw is None:
            raise ValueError("这项检验需要 --raw-gmdn 指向从 GMDN 获得的原始年表。")
        raw_dir = workspace / "data/raw/gmdn"
        raw_dir.mkdir(parents=True)
        for station in series_needed:
            for year in range(2006, 2026):
                filename = f"{station}_{year}.txt"
                if not (raw / filename).is_file():
                    raise FileNotFoundError(
                        f"缺少 {filename}。请先核对观测来源及完整时段。"
                    )
                digest = hashlib.sha256((raw / filename).read_bytes()).hexdigest()
                if digest != raw_hashes[filename]:
                    raise ValueError(
                        f"{filename} 与本稿所用数据的 SHA-256 不同，请核对提供方数据版本。"
                    )
                (raw_dir / filename).symlink_to((raw / filename).resolve())
    if channel_inputs is None:
        channels.RESULTS_DIR = str(workspace / "results_clean_network")
        channels.main()
        return
    required = [
        "gmdn_channel_residual.parquet",
        "gmdn_channel_sigma.parquet",
        "gmdn_channel_geometry.json",
    ]
    if analysis in ("events", "all"):
        required.append("gmdn_channel_residual_unit.parquet")
    if analysis in ("controls", "injection", "all"):
        required.extend(
            ["gmdn_station_common.parquet", "gmdn_channel_residual_unit.parquet"]
        )
    if analysis in ("injection", "all"):
        required.append("gmdn_channel_logcount.parquet")
    for name in required:
        src = channel_inputs / name
        if not src.is_file():
            raise FileNotFoundError(f"通道中间量缺失：{src}")
        (common / name).symlink_to(src.resolve())


def write_screen_table(results):
    """输入方向性事件结果目录；生成附录 A1 八个缪子候选的分期间隔均值与第二时期区间。"""
    data = json.loads((results / "sunward_muon_contrast_results.json").read_text())
    fields = ["E_sun", "xi_x", "E_field", "amp", "perp_amp", "xi_par", "xi_y", "xi_z"]
    with (results / "muon_screening_table.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "quantity",
                "auc_2006_2016",
                "selected",
                "auc_2017_2025",
                "ci95_low_2017_2025",
                "ci95_high_2017_2025",
            ]
        )
        for field in fields:
            early = data["discovery"][field]["near_0to6h"]["value"]
            later = data["validation"][field]["near_0to6h"]
            writer.writerow(
                [
                    field,
                    early,
                    int(field in data["candidates"]),
                    later["value"],
                    *later["ci95"],
                ]
            )


def run_tasks(workspace, results, analysis):
    """输入工作区、输出工作目录、任务选择。输出一列需要保存的结果文件名。"""
    import fit_muon_anisotropy_and_field_aligned_contrasts as direction

    # 先从 17 站状态和逐通道缪子观测重建所有俯仰角、矢量与沿场量。
    direction.main()
    files = ["losscone_index.json"]
    if analysis in ("events", "all"):
        import analyze_sunward_muon_contrast as event

        event.main()
        write_screen_table(results)
        files.extend(
            [
                "sunward_muon_contrast_results.json",
                "sunward_muon_contrast_epoch_hourly.csv",
                "sunward_muon_contrast_epoch_6h_bins.csv",
                "muon_screening_table.csv",
            ]
        )
    if analysis in ("field", "all"):
        import test_field_aligned_loss_cone_hypothesis as field

        field.main()
        files.extend(
            ["field_aligned_loss_cone_hypothesis_results.json", "pitch_epoch.csv"]
        )
    if analysis in ("controls", "all"):
        import check_sunward_muon_contrast_robustness as controls

        controls.main()
        files.extend(
            ["sunward_muon_contrast_robustness_results.json", "epoch_parts.csv"]
        )
    if analysis in ("injection", "all"):
        import check_muon_temperature_injection_and_interfaces as injection

        injection.main()
        files.append("muon_temperature_injection_and_interface_checks.json")
    return files


def main():
    """读命令行，仅在临时工作区生成中间文件；将选中检验的新结果写入输出目录。"""
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument(
        "--data", type=Path, required=True, help="包含主研究和次要检验的本地资料目录"
    )
    cli.add_argument("--raw-gmdn", type=Path, help="逐站原始 GMDN 年表目录")
    cli.add_argument(
        "--channel-inputs", type=Path, help="以前生成的通道残差、误差、几何等中间量目录"
    )
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument(
        "--analysis",
        choices=["all", "events", "field", "controls", "injection"],
        default="all",
    )
    args = cli.parse_args()
    if args.raw_gmdn is None and args.channel_inputs is None:
        cli.error("需要 --raw-gmdn 或 --channel-inputs")
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ["NETWORK_CONFIG"] = "clean_network"
    os.environ["GMDN_HEADER_LABELS"] = "0"  # 复现正文采用的已校对标签排列。
    with tempfile.TemporaryDirectory(prefix="muon-event-check-") as name:
        workspace = Path(name)
        source, results = stage_inputs(args.data, workspace, rebuild_muon=True)
        calibration = args.data / "secondary/neutron_monitor_diurnal_calibration.json"
        (results / calibration.name).symlink_to(calibration.resolve(strict=True))
        sys.path.insert(0, str(source))
        manifest = args.data / "primary/muon_external_input_manifest.json"
        raw_hashes = json.loads(manifest.read_text())["modern"]
        prepare_channels(
            workspace, args.raw_gmdn, args.channel_inputs, args.analysis, raw_hashes
        )
        for filename in run_tasks(workspace, results, args.analysis):
            shutil.copy2(results / filename, args.output / filename)


if __name__ == "__main__":
    main()
