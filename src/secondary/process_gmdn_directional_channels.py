"""
process_gmdn_directional_channels.py —— 把 GMDN 缪子望远镜各方向通道的逐小时计数处理成"去掉公共项的残差"（损失锥分析的输入）
======================================================================

这个文件做什么
--------------
GMDN 四个站（名古屋、霍巴特、科威特、圣马蒂纽）每个站有 13-17 个方向通道（V、N、S、E、W、NE……），
每个通道看天空中不同的方向。激波在上游留下的"损失锥"只影响顺着磁力线朝太阳看的那几个通道，
所以要保留各通道之间的差别，同时去掉所有通道共有的变化（宇宙线密度变化、大气温度效应）。

  第 1 步  读入原始文件（逐小时计数，已做气压改正），放到 2006-2025 的逐小时网格上
  第 2 步  每个通道去掉水平、慢漂移和平均日变化：a_c(t) = ln N_c(t) - 之前 27 天同一世界时小时的中位数   [%]
  第 3 步  台站公共项 m_i(t) = 该站各通道 a_c 的中位数；各通道对公共项的响应 g_c 用 2006-2016 年标定（过原点回归）
  第 4 步  残差 e_c = a_c - g_c m_i；统计误差 sigma_c = 100 / sqrt(N_c)   [%]
  第 5 步  水平跳变保护：e_c 的 48 h 尾随中位数绝对值 > 0.4% 的通道·小时作废（望远镜扩建、电子学更换后基线还没跟上）

全部只用当前及之前的数据（因果）。g_c 是中子监测器密度响应 kappa_s 的缪子版（正文公式 1 的通道响应系数）。

提供的函数
----------
parse_station_year(path)                 读一个台站-年份文件 -> DataFrame（索引为时间，列为方向通道）
trailing_same_hour_median(values, ...)   之前 27 天同一世界时小时的中位数
common_mode_response(a, common, train)   各通道对台站公共项的响应 g_c
main()

在工作包根目录运行
------------------
    python src/secondary/reproduce_directional_event_analyses.py --data data --raw-gmdn /本地/GMDN年表 --output 重算结果 --analysis all

产物
----
临时通道目录/gmdn_channel_residual.parquet   逐小时残差 e_c [%]，列名 "<台站>__<通道>"
临时通道目录/gmdn_channel_sigma.parquet      逐小时统计误差 sigma_c [%]，同样的列
临时通道目录/gmdn_channel_geometry.json      各通道的渐近观测方向（Okazaki et al. 2008 表 1）与标定出的 g_c
输出目录/gmdn_channels.json   覆盖率、g_c、作废比例等
"""
import os
import sys
import glob
import json
import numpy as np
import pandas as pd

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SRC_DIR)
RAW_DIR = os.path.join(ROOT_DIR, "data", "raw", "gmdn")
PROC_DIR = os.path.join(ROOT_DIR, "data", "proc")
RESULTS_DIR = os.path.join(ROOT_DIR, "results_clean_network")

STATIONS = ["Nagoya", "Hobart", "Kuwait", "SaoMartinho"]
GRID_START, GRID_END = "2006-01-01", "2025-12-31 23:00"
CALIBRATION_END = pd.Timestamp("2017-01-01", tz="UTC")          # 标定只用这之前的数据（与中子监测器相同）
KUWAIT_REALIGNED = pd.Timestamp("2023-09-01", tz="UTC")         # 科威特站迁址并重新对准，之后表 1 的方向不再适用
BASELINE_DAYS, BASELINE_MIN = 27, 14                            # 同一世界时小时的尾随中位数：27 天，至少 14 个有效值
STEP_WINDOW_H, STEP_LIMIT_PCT = 48, 0.4                         # 水平跳变保护
MAX_ABS_ANOMALY_PCT = 8.0                                       # |a_c| 超过这个值视为故障

# 各方向通道的渐近观测方向（地理纬度、经度 [度]，中位刚度 Pm 处）：Okazaki et al. (2008, ApJ 681, 693) 表 1
GEOMETRY = {
 "Nagoya": {"V": (28.0, 168.4, 59.4), "N": (47.0, 192.7, 64.6), "S": (2.9, 157.5, 62.6), "E": (10.8, 194.0, 66.5),
            "W": (40.2, 135.0, 61.8), "NE": (25.9, 209.4, 72.0), "NW": (64.3, 156.4, 66.6), "SE": (-6.6, 182.4, 69.3),
            "SW": (12.8, 131.1, 65.6), "N2": (56.1, 217.0, 83.0), "S2": (-14.1, 152.2, 80.5), "E2": (2.0, 206.8, 88.3),
            "W2": (40.4, 105.0, 79.3), "N3": (59.5, 236.1, 105.0), "S3": (-24.4, 149.6, 103.7), "E3": (-1.7, 213.4, 113.7),
            "W3": (35.6, 87.5, 103.0)},
 "Hobart": {"V": (-40.0, 170.5, 54.6), "N": (-17.5, 152.5, 59.0), "S": (-53.9, 206.0, 59.0), "E": (-18.6, 193.5, 59.0),
            "W": (-55.6, 132.4, 59.0), "NE": (-3.9, 176.0, 63.7), "NW": (-29.1, 125.8, 63.7), "SE": (-30.2, 214.8, 63.7),
            "SW": (-77.2, 171.6, 63.7), "N2": (0.2, 145.6, 76.7), "S2": (-57.6, 236.7, 76.3), "E2": (-6.4, 205.8, 76.3),
            "W2": (-53.2, 95.6, 76.3)},
 "SaoMartinho": {"V": (-22.6, 330.4, 55.6), "N": (5.3, 325.3, 59.8), "S": (-48.3, 347.2, 59.1), "E": (-10.7, 358.5, 61.7),
                 "W": (-29.1, 298.0, 58.3), "NE": (10.3, 350.3, 66.6), "NW": (-0.9, 299.0, 62.7), "SE": (-30.6, 11.2, 65.2),
                 "SW": (-56.8, 304.0, 62.3), "N2": (23.0, 322.5, 79.0), "S2": (-63.1, 8.8, 77.3), "E2": (-3.6, 12.9, 80.6),
                 "W2": (-27.7, 273.0, 75.0), "N3": (33.3, 321.5, 99.0), "S3": (-68.6, 32.6, 96.9), "E3": (-0.7, 20.0, 105.0),
                 "W3": (-23.7, 257.9, 98.8)},
 "Kuwait": {"V": (24.2, 77.2, 62.3), "N": (61.4, 76.3, 67.8), "S": (-11.9, 90.1, 69.4), "E": (18.1, 121.1, 73.5),
            "W": (12.6, 36.4, 66.0), "NE": (44.4, 127.9, 78.2), "NW": (45.1, 18.8, 72.9), "SE": (-6.0, 119.7, 82.3),
            "SW": (-17.4, 56.1, 73.4), "N2": (81.9, 58.9, 97.9), "S2": (-26.1, 95.9, 102.2), "E2": (15.9, 135.9, 109.8),
            "W2": (0.8, 15.8, 97.0)},
}


# 名古屋站新格式文件的表头把 39 度一组写成 "NE SE NW SW"，但数据列的实际顺序是 NE、NW、SE、SW（其他三站的表头就是这个顺序）。
# 也就是说表头里 SE 与 NW 两个标签对调了。依据有三条，互相独立：
#   (1) 名古屋大学的旧格式说明（nag_dbtext22.pdf 附录 II）列出的列顺序，与新格式逐列比对（process_nagoya_2001_2005_observations）后，这两列正好对调；
#   (2) 旧格式的参考计数 N0（说明文档表 II：NW 0.62、SW 0.60、NE 0.58、SE 0.58，单位 1e6 / h）与现代数据的计数比值，
#       只有把这两列对调才吻合（对调后 NW/NE = 1.055、SW/NE = 1.034、SE/NE = 0.998；文档给出 1.069、1.034、1.000）；
#   (3) 地磁的东西效应：带正电的初级粒子从西边来的截止刚度低、计数高。对调后 NW > NE、SW > SE，不对调则相反。
# 环境变量 GMDN_HEADER_LABELS=1 可以关掉这个改正（按表头原样），用来重现改正之前的结果。
HEADER_CORRECTIONS = {"Nagoya": {"SE": "NW", "NW": "SE"}}
USE_HEADER_LABELS = os.environ.get("GMDN_HEADER_LABELS") == "1"


def apply_header_corrections(station, table):
    """把某站计数表的列名改正过来（目前只有名古屋的 SE、NW 两列对调）。

    输入  station : 台站名；table : parse_station_year 的输出（列名取自文件表头）
    输出  列名改正后的表；设置了 GMDN_HEADER_LABELS=1 时原样返回
    例：名古屋表头写的 "SE" 那一列，实际是 NW 方向的通道 -> 改名为 "NW"
    """
    if USE_HEADER_LABELS:
        return table
    return table.rename(columns=HEADER_CORRECTIONS.get(station, {}))


def parse_station_year(path):
    """读一个台站-年份文件。数据块在一行星号之后；缺测写成 -9999999。

    列的顺序每个站不一样（名古屋是 NE SE NW SW，其余站是 NE NW SE SW；科威特站每个通道后面还跟一列误差），
    所以列名一律取自星号行的上一行（文件自己的表头），不能写死。
    输出  DataFrame：索引为 UTC 时间（小时起点），列为方向通道的计数 [次/小时]，缺测为 NaN
    """
    with open(path, "r", errors="replace") as f:
        lines = f.readlines()
    star = next(i for i, line in enumerate(lines) if line.strip().startswith("*" * 20))
    names = lines[star - 1].replace("Pres.", "Pres").split()
    assert names[:4] == ["year", "month", "day", "hour"], f"{path} 的表头不是预期的格式：{names[:6]}"
    rows = []
    for line in lines[star + 1:]:
        parts = line.split()
        if len(parts) != len(names):
            continue
        try:
            rows.append([float(x) for x in parts])
        except ValueError:
            continue
    table = pd.DataFrame(rows, columns=names)
    time = pd.to_datetime(dict(year=table.year.astype(int), month=table.month.astype(int), day=table.day.astype(int),
                               hour=table.hour.astype(int)), utc=True, errors="coerce")
    keep = [c for c in names[4:] if c != "Pres" and not c.endswith("_err")]
    table = table[keep]
    table = table.where(table > 0)                   # 缺测标记（负数）和零计数都当缺测
    table.index = time
    return table[~table.index.isna()]


def trailing_same_hour_median(values, days=BASELINE_DAYS, min_valid=BASELINE_MIN):
    """之前 days 天里同一世界时小时的中位数（不含当前小时）。

    输入  values : 形状 (n_hours,)，从 0 时起的逐小时序列
    输出  形状 (n_hours,)；有效值不足 min_valid 个时为 NaN
    做法：把序列折成 (天数, 24) 的表，每一列是同一个世界时小时；对每一列做"之前 days 行"的滚动中位数。
    例：days = 3，某一列为 [1, 2, 3, 10] -> 第 4 天的基线 = median(1, 2, 3) = 2
    """
    n_days = len(values) // 24
    table = pd.DataFrame(values[:n_days * 24].reshape(n_days, 24))        # reshape：每行一天，每列一个世界时小时
    baseline = table.shift(1).rolling(days, min_periods=min_valid).median()   # shift(1)：不含当天
    out = np.full(len(values), np.nan)
    out[:n_days * 24] = baseline.to_numpy().ravel()                       # ravel：再摊平成一维
    return out


def common_mode_response(a, common, train):
    """各通道对台站公共项的响应 g_c：a_c = g_c * m 的过原点回归斜率（只用标定期）。

    输入  a : DataFrame（小时 x 通道）[%]；common : 形状 (n_hours,) 的公共项 m [%]；train : 布尔数组
    输出  dict 通道 -> g_c（有效小时不足 2000 个时为 NaN）
    """
    response = {}
    for channel in a.columns:
        y = a[channel].to_numpy()
        ok = train & np.isfinite(y) & np.isfinite(common)
        response[channel] = float((y[ok] * common[ok]).sum() / (common[ok] ** 2).sum()) if ok.sum() >= 2000 else np.nan
    return response


def main():
    grid = pd.date_range(GRID_START, GRID_END, freq="1h", tz="UTC")
    train = np.asarray(grid < CALIBRATION_END)
    residual, residual_unit, sigma, report, geometry, station_common, anomaly_all, logcount_all = {}, {}, {}, {}, {}, {}, {}, {}
    for station in STATIONS:
        # ------------------------------------------------------------------
        # 第 1 步：读入并放到统一的逐小时网格上
        # ------------------------------------------------------------------
        files = sorted(glob.glob(os.path.join(RAW_DIR, f"{station}_*.txt")))
        counts = pd.concat([parse_station_year(p) for p in files]).sort_index()
        counts = counts[~counts.index.duplicated(keep="first")].reindex(grid)
        counts = apply_header_corrections(station, counts)
        if station == "Nagoya" and not USE_HEADER_LABELS:
            # 物理检验（东西效应）：改正标签之后，偏西的通道计数应当高于偏东的
            medians = counts.median()
            assert medians["NW"] > medians["NE"] and medians["SW"] > medians["SE"] and medians["W"] > medians["E"], \
                "名古屋各通道的计数不满足东西效应（西 > 东），通道标签可能有误"
        channels = [c for c in GEOMETRY[station] if c in counts.columns]
        counts = counts[channels]
        if station == "Kuwait":
            counts[grid >= KUWAIT_REALIGNED] = np.nan
        # ------------------------------------------------------------------
        # 第 2 步：每个通道去掉水平、慢漂移和平均日变化
        # ------------------------------------------------------------------
        log_counts = np.log(counts)
        for channel in channels:
            logcount_all[f"{station}__{channel}"] = log_counts[channel].to_numpy()   # ln N（check_muon_temperature_injection_and_interfaces 的注入检验从这里重走整条处理链）
        a = pd.DataFrame(index=grid, columns=channels, dtype=float)
        for channel in channels:
            values = log_counts[channel].to_numpy()
            a[channel] = 100.0 * (values - trailing_same_hour_median(values))
        a[a.abs() > MAX_ABS_ANOMALY_PCT] = np.nan
        # ------------------------------------------------------------------
        # 第 3 步：台站公共项与各通道的响应 g_c
        # ------------------------------------------------------------------
        enough = a.notna().sum(axis=1) >= 5
        common = a.median(axis=1).where(enough).to_numpy()
        response = common_mode_response(a, common, train)
        station_common[station] = common                          # 台站公共项 m_i（密度变化 + 温度效应），analyze_sunward_muon_contrast 的分解图用
        for channel in channels:
            anomaly_all[f"{station}__{channel}"] = a[channel].to_numpy()      # 去掉公共项之前的通道异常 a_c（check_muon_temperature_injection_and_interfaces 的注入检验用）
        # ------------------------------------------------------------------
        # 第 4 步：残差与统计误差
        # ------------------------------------------------------------------
        e = pd.DataFrame({c: a[c].to_numpy() - response[c] * common for c in channels}, index=grid)
        s = 100.0 / np.sqrt(counts)
        # ------------------------------------------------------------------
        # 第 5 步：水平跳变保护
        # ------------------------------------------------------------------
        drift = e.rolling(STEP_WINDOW_H, min_periods=24).median().shift(1)
        stepped = drift.abs() > STEP_LIMIT_PCT
        n_before = int(e.notna().sum().sum())
        e = e.mask(stepped)
        # 稳健性变体：不用逐通道的响应 g_c，直接减去公共项（g_c = 1）；同样做水平跳变保护
        e_unit = pd.DataFrame({c: a[c].to_numpy() - common for c in channels}, index=grid)
        e_unit = e_unit.mask(e_unit.rolling(STEP_WINDOW_H, min_periods=24).median().shift(1).abs() > STEP_LIMIT_PCT)
        for channel in channels:
            residual_unit[f"{station}__{channel}"] = e_unit[channel].to_numpy()
        for channel in channels:
            residual[f"{station}__{channel}"] = e[channel].to_numpy()
            # 统计误差不带掩码：读入时权重按"所用的那份残差是否有效"置零，g_c = 1 的变体才能用它自己的掩码
            sigma[f"{station}__{channel}"] = s[channel].to_numpy()
            lat, lon, rigidity = GEOMETRY[station][channel]
            geometry[f"{station}__{channel}"] = {"station": station, "channel": channel, "lat_asymp_deg": lat,
                                                 "lon_asymp_degE": lon, "Pm_GV": rigidity, "g_common": round(response[channel], 4)}
        quiet_scatter = {c: float(np.nanstd(e[c].to_numpy()[train])) for c in channels}
        report[station] = {"n_channels": len(channels), "coverage": round(float(e[channels[0]].notna().mean()), 3),
                           "coverage_all_channels": round(float(e.notna().to_numpy().mean()), 3),
                           "coverage_2017_2025": round(float(e[channels[0]].notna().to_numpy()[~train].mean()), 3),
                           "fraction_masked_by_step_guard": round(1.0 - int(e.notna().sum().sum()) / max(n_before, 1), 4),
                           "g_common": {c: round(response[c], 3) for c in channels},
                           "residual_std_pct": {c: round(quiet_scatter[c], 3) for c in channels},
                           "poisson_sigma_pct_median": {c: round(float(np.nanmedian(s[c])), 3) for c in channels}}
        print(f"{station:12s} 通道 {len(channels):2d} 个，覆盖率 {report[station]['coverage']:.2f}"
              f"（2017-2025：{report[station]['coverage_2017_2025']:.2f}），跳变保护作废 {100 * report[station]['fraction_masked_by_step_guard']:.1f}%，"
              f"V 通道残差标准差 {quiet_scatter['V']:.3f}%（泊松 {report[station]['poisson_sigma_pct_median']['V']:.3f}%），"
              f"g：V {response['V']:.2f}，最外侧 {response[channels[-1]]:.2f}", flush=True)
        # 物理检验：公共项主要是密度变化与温度效应，各通道的响应应接近 1；刚度高的外侧通道响应不应明显大于垂直通道
        assert 0.5 < response["V"] < 1.5, f"{station} 垂直通道对公共项的响应不在 0.5-1.5 之间，处理可能有误"
    out = pd.DataFrame(residual, index=grid).reset_index(names="time")
    out.to_parquet(os.path.join(PROC_DIR, "gmdn_channel_residual.parquet"), index=False)
    pd.DataFrame(residual_unit, index=grid).reset_index(names="time").to_parquet(
        os.path.join(PROC_DIR, "gmdn_channel_residual_unit.parquet"), index=False)
    pd.DataFrame(station_common, index=grid).reset_index(names="time").to_parquet(
        os.path.join(PROC_DIR, "gmdn_station_common.parquet"), index=False)
    pd.DataFrame(anomaly_all, index=grid).reset_index(names="time").to_parquet(
        os.path.join(PROC_DIR, "gmdn_channel_anomaly.parquet"), index=False)
    pd.DataFrame(logcount_all, index=grid).reset_index(names="time").to_parquet(
        os.path.join(PROC_DIR, "gmdn_channel_logcount.parquet"), index=False)
    pd.DataFrame(sigma, index=grid).reset_index(names="time").to_parquet(os.path.join(PROC_DIR, "gmdn_channel_sigma.parquet"), index=False)
    with open(os.path.join(PROC_DIR, "gmdn_channel_geometry.json"), "w") as f:
        json.dump({"source": "Okazaki et al. (2008), ApJ 681, 693, Table 1 (asymptotic direction at the median rigidity)",
                   "channels": geometry}, f, indent=1)
    report["header_corrections"] = {} if USE_HEADER_LABELS else HEADER_CORRECTIONS
    with open(os.path.join(RESULTS_DIR, "gmdn_channels.json"), "w") as f:
        json.dump(report, f, indent=1)
    print("已写出 gmdn_channel_residual.parquet、gmdn_channel_residual_unit.parquet、gmdn_channel_sigma.parquet、gmdn_channel_geometry.json")


if __name__ == "__main__":
    main()
