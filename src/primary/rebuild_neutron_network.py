"""目录：从外置的 NMDB 计数率重建修订稿的 17 站逐小时台网。
read_raw_station 合并历史及延长记录；read_candidate 与 raw_coverage 检查扩展候选站覆盖率。
calibrate_and_measure、quality_verdict 做标定与预定质量筛选；main 读原始输入、拟合并和随稿逐小时台网表比较。
运行：python rebuild_neutron_network.py --historic 历史率目录 --extension 延长率目录 --candidates 候选率目录 --output 重算目录。
使用包内的 OMNI、GLE 排除日期及输入清单。所有外置率文件均应由读者按观测提供方条件取得。
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from neutron_network_calibration import (
    CALIBRATION_END, POLAR_REFERENCE, CUTOFF_GV, network_coherent_despike, calibrate_viewing_directions,
    detrend_anomalies, estimate_density_response, estimate_station_noise, fit_network)

GRID_END = '2026-08-31 23:00'
MIN_COVERAGE_EARLY = MIN_COVERAGE_LATE = 0.75
MIN_R2 = 0.90
MAX_SPLIT_DLAMBDA_DEG = 20.
MAX_SIGMA_PCT = 1.
SAME_SITE = {'JUNG': 'JUNG1', 'IRK2':'IRKT'}
EXCLUDED = {'KIEL2','KIEL'}
BASE_STATIONS = ['THUL', 'INVK', 'APTY', 'OULU', 'NEWK', 'LMKS', 'ROME', 'ATHN', 'SOPO', 'KERG', 'MOSC', 'JUNG1']

def read_raw_station(code, grid, historic_dir, extension_dir):
    """读一个台站的计数率，归一化并做值域筛选。

    输入
        code : 台站代码，如 "OULU"
        grid : 逐小时时间轴（DatetimeIndex，UTC）
    输出
        Series r_s(t) = 计数率 / 标定期（2017 年以前）中位数；只保留 0.6 < r < 1.3。没有数据时返回 None。
    """
    parts = []
    historic = os.path.join(historic_dir, f"{code}.csv")
    if os.path.exists(historic):
        table = pd.read_csv(historic)
        table.columns = ["time", "rate"]
        parts.append(table)
    extension = os.path.join(extension_dir, f"{code}_ext.csv")
    if os.path.exists(extension):
        parts.append(pd.read_csv(extension))
    if not parts:
        return None
    series = pd.concat(parts)
    series["time"] = pd.to_datetime(series["time"], utc=True)
    series = series.drop_duplicates("time", keep="first").set_index("time")["rate"].reindex(grid)
    series = series.where((series > 0) & (series < 1e6))
    calibration_median = series[series.index < CALIBRATION_END].median()
    if not np.isfinite(calibration_median) or calibration_median == 0:
        return None
    normalized = series / calibration_median
    return normalized.where((normalized > 0.6) & (normalized < 1.3))

def read_candidate(code, grid, candidate_dir):
    """读一个 download_neutron_monitor_and_donki_inputs 下载的候选台站，做与基础台站相同的归一化和值域筛选。

    输入  code : 台站代码；grid : 逐小时时间网格（世界时）
    输出  Series，r_s(t) = 计数率 / 标定期（2017 年以前）中位数，无量纲，约为 1；缺测为 NaN。
          标定期完全没有数据的台站返回全 NaN。
    """
    table = pd.read_csv(os.path.join(candidate_dir, f"{code}.csv"))
    table["time"] = pd.to_datetime(table["time"], utc=True)      # 文件里是不带时区的世界时；空文件也能处理
    series = table.drop_duplicates("time", keep="first").set_index("time")["rate"].reindex(grid)
    series = series.where((series > 0) & (series < 1e6))
    calibration_median = series[series.index < CALIBRATION_END].median()
    if not np.isfinite(calibration_median):
        return series * np.nan
    normalized = series / calibration_median
    return normalized.where((normalized > 0.6) & (normalized < 1.3))


def raw_coverage(series):
    """两个时期里有数据的小时比例。返回 (2001-2016 的比例, 2017-2026 的比例)。"""
    early = series[series.index < CALIBRATION_END]
    late = series[series.index >= CALIBRATION_END]
    return float(early.notna().mean()), float(late.notna().mean())


def angle_difference(a, b):
    """两个经度之差的绝对值 [度]，考虑 360 度回绕。例：angle_difference(170, -170) = 20。"""
    return abs((a - b + 180.0) % 360.0 - 180.0)


def calibrate_and_measure(raw, dst, gle_dates):
    """对一组台站做第 3-5 步。

    输入  raw : DataFrame，归一化后的 r_s(t)；dst : 逐小时 Dst；gle_dates : 地面增强事件日期
    输出  dict：
        rates       去尖峰后的台站表
        removed     去尖峰删掉的掩码
        anomalies   去趋势异常 a'_s [%]
        calibration 台站 -> {lambda_asy_degE, coupling_scale, amp_pct, ut_max, r2, split_dlambda_deg}
        kappa       台站 -> kappa_s（估不出为 NaN）
        sigma       台站 -> sigma_s [%]（kappa 估不出的台站为 NaN）
        kappa_n_hours 用于估 kappa 的下降小时数
    """
    rates, removed = network_coherent_despike(raw)
    calibration = calibrate_viewing_directions(rates, dst, gle_dates)
    middle = pd.Timestamp("2009-01-01", tz="UTC")
    first_half = calibrate_viewing_directions(rates, dst, gle_dates, time_to=middle)
    second_half = calibrate_viewing_directions(rates, dst, gle_dates, time_from=middle)
    for station in calibration:
        a, b = first_half[station]["lambda_asy_degE"], second_half[station]["lambda_asy_degE"]
        calibration[station]["split_dlambda_deg"] = float(angle_difference(a, b)) if np.isfinite(a) and np.isfinite(b) else np.nan
    anomalies = detrend_anomalies(rates)
    kappa, n_hours = estimate_density_response(anomalies, dst)
    measurable = [s for s in anomalies.columns if np.isfinite(kappa[s])]
    noise = estimate_station_noise(anomalies[measurable], kappa, dst)
    sigma = {s: noise.get(s, np.nan) for s in anomalies.columns}
    return {"rates": rates, "removed": removed, "anomalies": anomalies, "calibration": calibration,
            "kappa": kappa, "sigma": sigma, "kappa_n_hours": n_hours}


def quality_verdict(station, measured):
    """按规则 c-e 判断一个候选台站是否合格。返回 (是否合格, 原因文字)。"""
    c = measured["calibration"][station]
    if not np.isfinite(c["r2"]) or c["r2"] < MIN_R2:
        return False, f"日变化拟合优度 r2 = {c['r2']:.2f} < {MIN_R2}"
    if not np.isfinite(c["split_dlambda_deg"]) or c["split_dlambda_deg"] > MAX_SPLIT_DLAMBDA_DEG:
        return False, f"前后两半标定经度相差 {c['split_dlambda_deg']:.0f} 度 > {MAX_SPLIT_DLAMBDA_DEG:.0f} 度"
    if not np.isfinite(measured["kappa"][station]):
        return False, "密度响应 kappa 估不出（下降小时数不足）"
    if not np.isfinite(measured["sigma"][station]) or measured["sigma"][station] > MAX_SIGMA_PCT:
        return False, f"宁静期噪声 sigma = {measured['sigma'][station]:.2f}% > {MAX_SIGMA_PCT}%"
    return True, "合格"



def main():
    """输入三个原始 CSV 目录、随稿数据目录和输出目录。输出逐小时 17 站谐波表与实测最大数值差。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path(__file__).resolve().parents[2] / 'data' / 'primary')
    for name in ('historic', 'extension', 'candidates', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.output.resolve() == args.data.resolve():
        raise ValueError('请让重建产物与随稿数据使用不同的目录。')
    input_manifest = json.loads((args.data / 'neutron_monitor_external_input_manifest.json').read_text())
    for group, files in input_manifest.items():
        for name, digest in files.items():
            input_file = getattr(args, group) / name
            if not input_file.exists() or sha256(input_file.read_bytes()).hexdigest() != digest:
                raise ValueError(f'请核对 {input_file} 是否为本研究所用观测快照。')
    grid = pd.date_range('2001-01-01', GRID_END, freq='h', tz='UTC')
    omni = pd.read_parquet(args.data / 'omni_hourly_2001_2026.parquet').set_index('time')
    dst = omni.Dst.reindex(grid)
    gle_dates = pd.read_csv(args.data / 'neutron_monitor_calibration_exclusion_dates.csv', comment='#')['event_date']
    decisions = {}
    raw = {code: read_raw_station(code, grid, args.historic, args.extension) for code in BASE_STATIONS if code not in EXCLUDED}
    candidates = sorted(Path(f).stem for f in input_manifest["candidates"])
    for code in candidates:
        if code in BASE_STATIONS or code in EXCLUDED:
            continue
        if code not in CUTOFF_GV:
            decisions[code] = {"selected": False, "reason": "没有截止刚度资料"}
            continue
        series = read_candidate(code, grid, args.candidates)
        early, late = raw_coverage(series)
        entry = {"coverage_2001_2016": round(early, 3), "coverage_2017_2026": round(late, 3)}
        if code in SAME_SITE:
            entry.update(selected=False, reason=f"与 {SAME_SITE[code]} 同址")
        elif early < MIN_COVERAGE_EARLY or late < MIN_COVERAGE_LATE:
            entry.update(selected=False, reason=f"覆盖率不足（要求 {MIN_COVERAGE_EARLY} / {MIN_COVERAGE_LATE}）")
        else:
            raw[code] = series
        decisions[code] = entry
    raw = pd.DataFrame(raw, index=grid)
    print(f"覆盖率筛选后：{len(raw.columns)} 个台站 = {len(BASE_STATIONS)} 个基础台站 + {sorted(set(raw.columns) - set(BASE_STATIONS))}", flush=True)

    # ------------------------------------------------------------------
    # 第 3-6 步：去尖峰、标定、测 kappa 与 sigma；质量筛选；有落选就用剩下的台站重做
    # ------------------------------------------------------------------
    for round_number in (1, 2, 3):
        measured = calibrate_and_measure(raw, dst, gle_dates)
        rejected = []
        for code in raw.columns:
            if code in BASE_STATIONS:
                continue
            passed, reason = quality_verdict(code, measured)
            if not passed:
                rejected.append(code)
                decisions[code].update(selected=False, reason=reason)
        print(f"第 {round_number} 轮质量筛选：落选 {rejected}", flush=True)
        if not rejected:
            break
        raw = raw.drop(columns=rejected)
    stations = list(raw.columns)
    for code in stations:
        if code not in BASE_STATIONS:
            decisions[code].update(selected=True, reason="合格")
    rates, anomalies = measured["rates"], measured["anomalies"]
    calibration, kappa, sigma = measured["calibration"], measured["kappa"], measured["sigma"]

    print(f"\n入选台网（{len(stations)} 站）。各站观测经度、耦合尺度、密度响应、噪声：")
    for s in sorted(stations, key=lambda s: calibration[s]["lambda_asy_degE"]):
        c = calibration[s]
        print(f"   {s:6s} Rc={CUTOFF_GV[s]:5.2f} GV  lambda={c['lambda_asy_degE']:7.1f} 度  c={c['coupling_scale']:.2f}  "
              f"r2={c['r2']:.3f}  两半差={c['split_dlambda_deg']:4.1f} 度  kappa={kappa[s]:.2f}  sigma={sigma[s]:.2f}%"
              f"{'' if s in BASE_STATIONS else '   <- 新增'}")
    # 物理检验：极区参考站的 kappa 按定义约为 1；高截止刚度台站的响应应更弱
    assert abs(np.mean([kappa[s] for s in POLAR_REFERENCE]) - 1.0) < 0.05, "极区参考站的 kappa 应约为 1"
    assert kappa["ATHN"] < kappa["ROME"] < kappa["OULU"], "kappa 应随截止刚度增大而减小（雅典 < 罗马 < 奥卢）"

    # ------------------------------------------------------------------
    # 第 7 步：逐小时拟合，并补上下游脚本要用的列
    # ------------------------------------------------------------------
    lambda_asy = np.array([calibration[s]["lambda_asy_degE"] for s in stations])
    coupling = np.array([calibration[s]["coupling_scale"] for s in stations])
    kappa_array = np.array([kappa[s] for s in stations])
    sigma_array = np.array([sigma[s] for s in stations])
    print("逐小时拟合 ...", flush=True)
    table = fit_network(anomalies, stations, lambda_asy, coupling, kappa_array, sigma=sigma_array)
    legacy = fit_network(anomalies, stations, lambda_asy, coupling, np.ones(len(stations)), reject_sigma=None)
    low = [s for s in stations if CUTOFF_GV[s] <= 2.5]
    low_index = [stations.index(s) for s in low]
    fit_low = fit_network(anomalies, low, lambda_asy[low_index], coupling[low_index], kappa_array[low_index],
                          sigma=sigma_array[low_index])
    table["A1_phase"] = (np.arctan2(table["As"], table["Ac"]) * 24 / (2 * np.pi)) % 24
    th18, th12 = 2 * np.pi * 18 / 24, 2 * np.pi * 12 / 24
    table["A_c18"] = table["Ac"] * np.cos(th18) + table["As"] * np.sin(th18)
    table["A_c12"] = table["Ac"] * np.cos(th12) + table["As"] * np.sin(th12)
    table["A1_legacy"], table["A0_legacy"] = legacy["A1"], legacy["A0"]
    table["A1_low"] = fit_low["A1"].where(fit_low["n_sta"] >= 5)        # 低截止刚度子网至少 5 站才用
    table["disp_low"] = fit_low["disp"].where(fit_low["n_sta"] >= 5)
    table["n_low"] = fit_low["n_sta"]

    # 逐小时与论文输入对照，包括缺测位置及全部列。
    published = pd.read_parquet(args.data / 'neutron_monitor_anisotropy_hourly.parquet').set_index('time')
    pd.testing.assert_index_equal(table.index, published.index, check_names=False)
    assert list(table.columns) == list(published.columns), '小时表的列名或次序发生变化。'
    equal = np.allclose(table.to_numpy(), published.to_numpy(), rtol=0, atol=1.e-12, equal_nan=True)
    largest = float(np.nanmax(np.abs(table.to_numpy() - published.to_numpy())))
    assert equal, f'17 站小时表与随稿输入不一致，最大绝对差 {largest}。'
    expected_sites = json.loads((args.data / 'neutron_monitor_network_selection.json').read_text())['stations']
    assert stations == expected_sites, '台网筛选结果发生变化。'
    table.reset_index(names='time').to_parquet(args.output / 'neutron_monitor_anisotropy_hourly.parquet', index=False)
    (args.output / 'neutron_network_rebuild_check.json').write_text(json.dumps({'stations': stations, 'hours': len(table), 'max_absolute_difference': largest}, indent=2) + '\n')
    print(f'全部 {len(table)} 小时、{len(stations)} 台站，最大绝对差 {largest}。')


if __name__ == '__main__':
    main()
