"""目录：跨四站和历史名古屋的计数率换算及方向差。
parse_station_year、parse_old_format 解析现代和历史观测；apply_header_corrections 实施名古屋 SE/NW 标签更正。
calibrate_channels 计算逐通道残差、误差及共同响应；process_station 处理历史计数。
geo_to_gse_matrices 与 muon_geometry 计算观测方向；cone_excess 计算锥内减参照带并合并台站。
modern_contrasts 和 historic_contrasts 返回以 UTC 小时为索引的方向差（百分数）。由 rebuild_muon_observations.py 调用。
"""
import os
import numpy as np
import pandas as pd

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
#   (1) 名古屋大学的旧格式说明（nag_dbtext22.pdf 附录 II）列出的列顺序，与新格式逐列比对后，这两列正好对调；
#   (2) 旧格式的参考计数 N0（说明文档表 II：NW 0.62、SW 0.60、NE 0.58、SE 0.58，单位 1e6 / h）与现代数据的计数比值，
#       只有把这两列对调才吻合（对调后 NW/NE = 1.055、SW/NE = 1.034、SE/NE = 0.998；文档给出 1.069、1.034、1.000）；
#   (3) 地磁的东西效应：带正电的初级粒子从西边来的截止刚度低、计数高。对调后 NW > NE、SW > SE，不对调则相反。
# 本修订稿固定采用经物理检验的更正映射。
HEADER_CORRECTIONS = {"Nagoya": {"SE": "NW", "NW": "SE"}}
USE_HEADER_LABELS = False


def apply_header_corrections(station, table):
    """把某站计数表的列名改正过来（目前只有名古屋的 SE、NW 两列对调）。

    输入  station : 台站名；table : parse_station_year 的输出（列名取自文件表头）
    输出  列名改正后的表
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

def calibrate_channels(raw_dir, filenames):
    """输入现代年度文件目录；返回几何、残差和泊松统计误差（T,C）。"""
    grid = pd.date_range(GRID_START, GRID_END, freq="1h", tz="UTC")
    train = np.asarray(grid < CALIBRATION_END)
    residual, sigma, report, geometry = {}, {}, {}, {}
    for station in STATIONS:
        # ------------------------------------------------------------------
        # 第 1 步：读入并放到统一的逐小时网格上
        # ------------------------------------------------------------------
        files = [raw_dir / name for name in sorted(filenames) if name.startswith(station + "_")]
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
        for channel in channels:
            residual[f"{station}__{channel}"] = e[channel].to_numpy()
            # 统计误差不带掩码：读入时权重按"所用的那份残差是否有效"置零，g_c = 1 的变体才能用它自己的掩码（GPT 第 17 轮指出）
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
    return geometry, pd.DataFrame(residual, index=grid), pd.DataFrame(sigma, index=grid)

def geo_to_gse_matrices(times):
    """每个时刻的 GEO -> GSE 旋转矩阵（Hapgood 1992, Planet. Space Sci. 40, 711）。

    输入  times : DatetimeIndex（UTC），取各小时的中点更准，这里由调用者决定
    输出  形状 (T, 3, 3)；v_gse = R @ v_geo（@ 是矩阵乘法）
    GEO：z 沿地球自转轴，x 指向格林尼治子午线与赤道的交点。GSE：x 指向太阳，z 指向黄道北，y 指向黄昏一侧。
    """
    t = pd.DatetimeIndex(times)
    midnight = t.normalize()
    mjd0 = ((midnight - pd.Timestamp("1858-11-17", tz="UTC")) / pd.Timedelta(days=1)).to_numpy()
    ut = ((t - midnight) / pd.Timedelta(hours=1)).to_numpy()
    t0 = (mjd0 - 51544.5) / 36525.0
    theta = np.radians(100.461 + 36000.770 * t0 + 15.04107 * ut)               # 格林尼治恒星时
    eps = np.radians(23.439 - 0.013 * t0)                                      # 黄赤交角
    m = np.radians(357.528 + 35999.050 * t0 + 0.04107 * ut)                    # 太阳平近点角
    lam = np.radians(280.460 + 36000.772 * t0 + 0.04107 * ut) + np.radians((1.915 - 0.0048 * t0) * np.sin(m) + 0.020 * np.sin(2 * m))
    zeros, ones = np.zeros(len(t)), np.ones(len(t))

    def about_z(angle):   # Hapgood 的 <angle, Z>
        return np.stack([np.stack([np.cos(angle), np.sin(angle), zeros], -1), np.stack([-np.sin(angle), np.cos(angle), zeros], -1),
                         np.stack([zeros, zeros, ones], -1)], -2)

    def about_x(angle):   # Hapgood 的 <angle, X>
        return np.stack([np.stack([ones, zeros, zeros], -1), np.stack([zeros, np.cos(angle), np.sin(angle)], -1),
                         np.stack([zeros, -np.sin(angle), np.cos(angle)], -1)], -2)

    gei_to_geo = about_z(theta)                                 # T1
    gei_to_gse = about_z(lam) @ about_x(eps)                    # T2
    return gei_to_gse @ np.transpose(gei_to_geo, (0, 2, 1))


def muon_geometry(channels):
    """缪子各通道的渐近观测方向在 GEO 坐标的单位矢量。输出 (列名列表, 台站名数组, 形状 (C, 3) 的矢量)。"""
    names = list(channels)
    lat = np.radians([channels[n]["lat_asymp_deg"] for n in names])
    lon = np.radians([channels[n]["lon_asymp_degE"] for n in names])
    vectors = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=1)
    return names, np.array([channels[n]["station"] for n in names]), vectors


def weighted_group_mean(values, weights, member):
    """按行求"属于 member 的列"的加权平均。values、weights、member 形状都是 (T, C)。

    输出 (平均值 (T,), 权重和 (T,))；某一行没有成员时平均值为 NaN、权重和为 0。
    """
    w = np.where(member & np.isfinite(values), weights, 0.0)
    total = w.sum(axis=1)
    mean = np.where(total > 0, (w * np.nan_to_num(values)).sum(axis=1) / np.where(total > 0, total, 1.0), np.nan)
    return mean, total

EXTRA_SIGMA_PCT = 0.10
BASE_CONE, BASE_BAND = (0., 45.), (60., 120.)
MUON_STATIONS = tuple(STATIONS)
SUN_DIRECTION = np.array([1., 0., 0.])
def pitch_angle(view_gse, b):
    """每小时每个通道的观测方向与"沿磁力线朝太阳方向"的夹角。

    输入  view_gse (T, C, 3)、b (T, 3) 或 (3,)（固定方向）
    输出  alpha (T, C) [度]；b 缺测的小时整行为 NaN
    """
    b_full = np.broadcast_to(b, (view_gse.shape[0], 3))            # broadcast_to：把一个固定方向复制成每小时一行
    cos_alpha = np.einsum("tcj,tj->tc", view_gse, b_full)
    return np.degrees(np.arccos(np.clip(cos_alpha, -1.0, 1.0)))


def cone_excess(residual, weights, stations_of, alpha, cone=BASE_CONE, band=BASE_BAND, use_stations=MUON_STATIONS):
    """锥内通道的平均残差 减 参照带通道的平均残差（每站内先做差，再按方差倒数加权合并）。

    输入
        residual, weights, alpha : 形状 (T, C)
        cone, band   : (下限, 上限) [度]，例：(0, 45) 是朝太阳一端的锥，(135, 180) 是背向太阳一端的锥
        use_stations : 用哪些台站
    输出  形状 (T,) [%]，盈余为正；没有可用台站的小时为 NaN
    在台站内做差是为了消掉各站自己的公共涨落（温度效应等）。
    """
    inside = (alpha >= cone[0]) & (alpha <= cone[1])
    reference = (alpha >= band[0]) & (alpha <= band[1])
    numerator, denominator = np.zeros(residual.shape[0]), np.zeros(residual.shape[0])
    for station in use_stations:
        cols = np.where(stations_of == station)[0]
        mean_in, w_in = weighted_group_mean(residual[:, cols], weights[:, cols], inside[:, cols])
        mean_ref, w_ref = weighted_group_mean(residual[:, cols], weights[:, cols], reference[:, cols])
        usable = (w_in > 0) & (w_ref > 0)
        contrast = np.where(usable, mean_in - mean_ref, 0.0)
        inverse_variance = np.where(usable, 1.0 / (1.0 / np.where(w_in > 0, w_in, 1.0) + 1.0 / np.where(w_ref > 0, w_ref, 1.0)), 0.0)
        numerator += inverse_variance * contrast
        denominator += inverse_variance
    return np.where(denominator > 0, numerator / np.where(denominator > 0, denominator, 1.0), np.nan)

OLD_ORDER = ["upper", "lower", "V", "N", "E", "S", "W", "NE", "SE", "SW", "NW", "N2", "E2", "S2", "W2", "N3", "E3", "S3", "W3"]
MISSING = 9999
CONFIRMATION_YEARS = (2001, 2002, 2003, 2004, 2005)
OVERLAP_YEAR = 2006                      # 新旧两种格式都有的年份，只用来核对，不属于验证性样本


def parse_old_format(path):
    """读一个旧格式文件。

    输入  path : nagYY.txt 的路径
    输出  DataFrame，索引为逐小时 UTC，17 列（V、N、E、S、...，新格式的通道名），值是 W_p [%]；缺测为 NaN
    """
    times, rows = [], []
    with open(path) as f:
        for line in f:
            if len(line) < 88:
                continue
            year, day_of_year, hour = int(line[0:4]), int(line[4:8]), int(line[8:12]) // 100
            values = [int(line[12 + 4 * k:16 + 4 * k]) for k in range(len(OLD_ORDER))]
            times.append(pd.Timestamp(year=year, month=1, day=1, tz="UTC") + pd.Timedelta(days=day_of_year - 1, hours=hour))
            rows.append([np.nan if v == MISSING else v / 100.0 for v in values])
    table = pd.DataFrame(rows, index=pd.DatetimeIndex(times), columns=OLD_ORDER)
    return table.drop(columns=["upper", "lower"])


def process_station(wp, offsets, responses):
    """与 process_gmdn_directional_channels 相同的处理（第 2-5 步），只是输入已经是对数强度。

    输入
        wp        : DataFrame (T, 17)，W_p [%]（= 100 ln N + 常数）
        offsets   : dict 通道 -> 常数 k_c，使 100 ln N = W_p + k_c（由 2006 年新旧格式比对得到）
        responses : dict 通道 -> g_c（2006-2016 年标定的现成值）
    输出  (residual, residual_unit, sigma)，都是 DataFrame (T, 17) [%]
    """
    names = list(wp.columns)
    anomaly = pd.DataFrame(index=wp.index, columns=names, dtype=float)
    for name in names:
        values = wp[name].to_numpy() / 100.0                      # 换成 ln N（差一个常数），与 process_gmdn_directional_channels 的输入一致
        anomaly[name] = 100.0 * (values - trailing_same_hour_median(values))
    anomaly[anomaly.abs() > MAX_ABS_ANOMALY_PCT] = np.nan
    enough = anomaly.notna().sum(axis=1) >= 5
    common = anomaly.median(axis=1).where(enough).to_numpy()
    guard = lambda e: e.mask(e.rolling(STEP_WINDOW_H, min_periods=24).median().shift(1).abs() > STEP_LIMIT_PCT)
    residual = guard(pd.DataFrame({n: anomaly[n].to_numpy() - responses[n] * common for n in names}, index=wp.index))
    residual_unit = guard(pd.DataFrame({n: anomaly[n].to_numpy() - common for n in names}, index=wp.index))
    counts = pd.DataFrame({n: np.exp((wp[n].to_numpy() + offsets[n]) / 100.0) for n in names}, index=wp.index)
    return residual, residual_unit, 100.0 / np.sqrt(counts)


def sunward_series(residual, residual_unit, sigma, geometry):
    """名古屋单站的 E_sun 及方案里写的变体。

    输入  residual 等 : DataFrame (T', 17)，索引是 index 的一个连续子段
    输出  DataFrame（索引同输入）：E_sun、E_sun_unit、E_antisun、E_sun_cone60
    """
    names, stations_of, geo_vectors = muon_geometry(geometry)
    cols = [k for k, s in enumerate(stations_of) if s == "Nagoya"]
    order = [names[k].split("__")[1] for k in cols]               # 几何表里名古屋各通道的顺序
    rotation = geo_to_gse_matrices(residual.index + pd.Timedelta(minutes=30))
    view = np.einsum("tij,cj->tci", rotation, geo_vectors[cols])
    angle = pitch_angle(view, SUN_DIRECTION)
    stations = stations_of[cols]

    def contrast(table, **kwargs):
        values = table[order].to_numpy(float)
        errors = sigma[order].to_numpy(float)
        weights = 1.0 / (errors ** 2 + EXTRA_SIGMA_PCT ** 2)
        weights = np.where(np.isfinite(values) & np.isfinite(weights), weights, 0.0)
        return cone_excess(values, weights, stations, angle, use_stations=("Nagoya",), **kwargs)

    return pd.DataFrame({"E_sun": contrast(residual), "E_sun_unit": contrast(residual_unit),
                         "E_antisun": contrast(residual, cone=(135.0, 180.0)),
                         "E_sun_cone60": contrast(residual, cone=(0.0, 60.0), band=(75.0, 120.0))}, index=residual.index)


def historic_contrasts(historic_dir, modern_dir, geometry, hourly_index):
    """输入 2001–2006 年旧年表、现代对照年表、标定常数和公共 UTC 网格，输出早期名古屋四列方向差。"""
    responses = {key.split("__")[1]: value["g_common"] for key, value in geometry.items() if value["station"] == "Nagoya"}

    # ---- 第 1、2 步：重叠年份核对，并得到 W_p -> 计数的换算常数 ----
    old_overlap = parse_old_format(os.path.join(historic_dir, f"nag{OVERLAP_YEAR % 100:02d}.txt"))
    new_counts = parse_station_year(os.path.join(modern_dir, f"Nagoya_{OVERLAP_YEAR}.txt"))
    new_overlap = 100.0 * np.log(apply_header_corrections("Nagoya", new_counts))
    shared = old_overlap.index.intersection(new_overlap.index)
    offsets, worst_spread = {}, 0.0
    for name in old_overlap.columns:
        difference = (new_overlap.loc[shared, name] - old_overlap.loc[shared, name]).dropna()
        offsets[name] = float(difference.median())
        spread = float(difference.quantile(0.99) - difference.quantile(0.01))
        worst_spread = max(worst_spread, spread)
        correlation = old_overlap.loc[shared, name].diff().corr(new_overlap.loc[shared, name].diff())
        assert correlation > 0.9999, f"旧格式的 {name} 列与新格式不对应（差分相关 {correlation:.4f}），列顺序可能不对"
    assert worst_spread < 0.02, f"新旧格式之差应当是常数，实际散布 {worst_spread:.3f}%"
    print(f"第 2 步：17 个通道新旧格式逐列一致，差值的散布最大 {worst_spread:.4f}%", flush=True)

    # ---- 第 3、4 步：2001-2005 年 ----
    wp = pd.concat([parse_old_format(os.path.join(historic_dir, f"nag{year % 100:02d}.txt")) for year in CONFIRMATION_YEARS]).sort_index()
    grid = pd.date_range(f"{CONFIRMATION_YEARS[0]}-01-01", f"{CONFIRMATION_YEARS[-1]}-12-31 23:00", freq="1h", tz="UTC")
    wp = wp[~wp.index.duplicated(keep="first")].reindex(grid)
    residual, residual_unit, sigma = process_station(wp, offsets, responses)
    series = sunward_series(residual, residual_unit, sigma, geometry)
    out = pd.DataFrame(index=hourly_index, columns=series.columns, dtype=float)
    out.loc[series.index] = series.to_numpy()
    return out


def modern_contrasts(geometry, residual, sigma, index):
    """输入四站的通道几何、残差与计数率误差表和输出网格；输出两列 (T,2) 的沿日地线方向差。"""
    names, stations, vectors = muon_geometry(geometry)
    times = residual.index
    values = residual[names].to_numpy(float)
    errors = sigma[names].to_numpy(float)
    weights = 1.0 / (errors ** 2 + EXTRA_SIGMA_PCT ** 2)
    weights = np.where(np.isfinite(values) & np.isfinite(weights), weights, 0.0)
    rotations = geo_to_gse_matrices(times + pd.Timedelta(minutes=30))
    directions = np.einsum('tij,cj->tci', rotations, vectors)
    angles = pitch_angle(directions, SUN_DIRECTION)
    contrasts = pd.DataFrame(index=times)
    contrasts['E_sun'] = cone_excess(values, weights, stations, angles)
    contrasts['E_antisun'] = cone_excess(values, weights, stations, angles, cone=(135.,180.))
    return contrasts.reindex(index)
