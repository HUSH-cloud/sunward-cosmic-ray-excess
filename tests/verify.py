"""目录：从仓库根目录运行 python tests/verify.py 校验文件和论文中的对照数。
read_json 读取 JSON。verify_archive 核对文件与事件数。verify_run 比较重算与归档结果。
指定 --recomputed build 可核对完整复算。只输出检查状态，不写入文件。
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PRIMARY = ROOT / "data/primary"


def read_json(path):
    """输入文件路径，返回字典。无适用事件的未定义统计量按空值处理。"""
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda value: None)


def verify_archive():
    """输入为发行目录中的文件，不返回数值。遇到校验失败即终止。"""
    lines = (ROOT / "SHA256SUMS").read_text().splitlines()
    for line in lines:
        expected, filename = line.split("  ", 1)
        actual = hashlib.sha256((ROOT / filename).read_bytes()).hexdigest()
        assert expected == actual, f"文件校验值不符 {filename}"
    # 单位数日期也须解析。2024/09/4 是易漏读的一个抛射物起始时间。
    arrivals = pd.read_csv(PRIMARY / "merged_interplanetary_disturbance_arrivals.csv",
                           parse_dates=["time", "rc_icme_start", "rc_icme_end"])
    linked = arrivals.source.str.startswith("RC")
    assert len(arrivals) == 932 and linked.sum() == 498, "扰动目录与已核样本不符"
    assert arrivals.time.is_unique and (linked == arrivals.rc_icme_start.notna()).all(), "缺少 ICME 起始时间"
    assert (arrivals.loc[linked, "rc_icme_end"] >= arrivals.loc[linked, "rc_icme_start"]).all(), "ICME 时间顺序错误"
    start = arrivals.set_index("time").loc[pd.Timestamp("2024-09-04 10:32Z"), "rc_icme_start"]
    assert start == pd.Timestamp("2024-09-04 14:00Z"), "未正确读取 9 月 4 日的抛射物起始时间"
    main = read_json(PRIMARY / "primary_result_reference.json")
    assert main["gmdn_five_day_icme"]["n_selected"] == 140, "五天样本应有 140 次到达"
    assert main["gmdn_seven_day_icme"]["n_selected"] == 90, "七天样本应有 90 次到达"
    assert main["nagoya_five_day"]["n_selected"] == 55, "名古屋样本数不符"
    assert main["shock_clock"]["counts"]["unique"] == 37, "上游激波匹配数不符"
    with (RESULTS / "epoch_intervals.csv").open() as stream:
        final_bin = next(row for row in csv.DictReader(stream) if int(row["bin_start"]) == -6)
    assert abs(float(final_bin["difference"]) - 0.0840219162) < 1e-9, "朝日方向差与原始结果不符"
    event = read_json(RESULTS / "event_consistency.json")["3"]["all"]
    assert (event["positive"], event["n"]) == (102, 140), "逐事件方向统计不符"
    forecast = read_json(RESULTS / "arrival_ablation.json")
    assert forecast["window_events"] == 119, "预报事件分母不符"
    assert forecast["covered"] == {"base": 64, "all": 78, "others": 75, "sun": 80}, "告警数不符"
    print(f"Verified {len(lines)} checksums, event samples and operating points.")


def verify_run(directory):
    """输入重算目录，比较字典和数据表。结果不符时提示对应文件。"""
    assert read_json(directory / "primary_results.json") == read_json(
        PRIMARY / "primary_result_reference.json"
    ), "主研究的分组结果不一致"
    for name in ["arrival_ablation", "event_consistency", "intensity_physics",
                 "day_ahead_storm_forecast", "short_lead_forecast_icme_strict",
                 "short_lead_forecast_arrival", "short_lead_forecast_storm"]:
        filename = name + ".json"
        assert read_json(directory / filename) == read_json(RESULTS / filename), filename
    for filename in ["epoch_intervals.csv", "paired_contrasts.csv", "response_ranks.csv"]:
        pd.testing.assert_frame_equal(pd.read_csv(directory / filename),
                                      pd.read_csv(RESULTS / filename),
                                      check_exact=False, rtol=1e-9, atol=1e-10)
    print("Recomputed statistics agree with the archived values.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--recomputed", type=Path)
    args = parser.parse_args()
    verify_archive()
    if args.recomputed:
        verify_run(args.recomputed)
