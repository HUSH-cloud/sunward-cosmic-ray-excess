"""
fit_muon_anisotropy_and_field_aligned_contrasts.py —— 逐小时的"损失锥"指标：顺着磁力线朝太阳看的方向上，宇宙线是不是少了？
======================================================================

这个文件做什么
--------------
物理图像：激波后面宇宙线密度低；沿磁力线从那里跑出来的粒子少，于是在"顺着磁力线朝太阳看"的方向上
出现一个亏损（损失锥），它以近光速沿磁力线先于激波到达地球。本脚本把这个图像变成逐小时的数：

  第 1 步  磁场方向：OMNI 实测 IMF（GSE）的 3 小时尾随矢量平均；b = 沿磁力线朝太阳一端的单位矢量
  第 2 步  缪子各通道的观测方向：渐近方向（地理纬度、经度）转到 GSE 坐标（Hapgood 1992）
  第 3 步  俯仰角 alpha = 观测方向与 b 的夹角（alpha 小 = 顺着磁力线朝太阳看）
  第 4 步  缪子损失锥亏损 D_mu：每个站内，alpha <= 45 度的通道平均残差 减 60-120 度的通道平均残差，取负号；各站加权平均
  第 5 步  缪子一阶各向异性矢量 xi（每站一个自由常数项的加权最小二乘），沿磁场分量 xi_par = xi . b
  第 6 步  中子监测器损失锥亏损 D_nm：黄道面内同样的划分（观测经度用标定的 lambda_asy）
  第 7 步  叠加历元图用的"按俯仰角分档的平均残差"（每 30 度一档）

全部因果：某一小时的量只用这一小时及之前的数据。

提供的函数
----------
geo_to_gse_matrices(times)           每个时刻的 GEO -> GSE 旋转矩阵，形状 (T, 3, 3)
sunward_field_direction(imf, index)  沿磁力线朝太阳的单位矢量 b，形状 (T, 3)
muon_geometry()                      缪子各通道在 GEO 坐标的单位矢量
muon_losscone(...)                   第 3-5、7 步（缪子）
neutron_losscone(...)                第 6、7 步（中子监测器）
main()

在工作包根目录运行
------------------
    python src/secondary/reproduce_directional_event_analyses.py --data data --raw-gmdn /本地/GMDN年表 --output 重算结果 --analysis all

产物
----
临时小时表目录/muon_anisotropy_and_field_aligned_contrasts_hourly.parquet   逐小时：D_mu、D_mu_err、n_mu_stations、xi_par、xi_perp、xi_amp、D_nm、
                                           pa_mu_0..5、pa_nm_0..5（各俯仰角档的平均残差）、field_ok
输出目录/losscone_index.json   覆盖率、噪声水平、几何检验
"""
import os
import sys
import json
import numpy as np
import pandas as pd

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)
from analysis_core import ROOT_DIR, PROC_DIR, RESULTS_DIR, EPOCH, STATIONS, load_hourly

CONE_DEG = 45.0                       # 损失锥内：俯仰角 <= 45 度
REFERENCE_DEG = (60.0, 120.0)         # 参照带：60-120 度（大致垂直于磁力线）
PITCH_BIN_EDGES = (0, 30, 60, 90, 120, 150, 180)
FIELD_SMOOTH_H = 3                    # 磁场方向用 3 小时尾随矢量平均
EXTRA_SIGMA_PCT = 0.10                # 缪子通道在泊松误差之外的附加误差（残差的实际散布约 0.13-0.17%）
POLAR_VIEWERS = ("THUL", "SOPO")      # 指向极区的中子监测器：与黄道面内的磁力线总是近乎垂直，不用于损失锥划分
PARKER_SUNWARD = np.array([np.cos(np.radians(45.0)), -np.sin(np.radians(45.0)), 0.0])   # 名义螺旋朝太阳一端（太阳以西 45 度）


# ======================================================================
# 第 1、2 步：坐标与磁场方向
# ======================================================================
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
    return gei_to_gse @ np.transpose(gei_to_geo, (0, 2, 1))     # GEO -> GEI（T1 的转置）再 -> GSE


def sunward_field_direction(imf, index, smooth_hours=FIELD_SMOOTH_H):
    """沿实测磁力线、朝太阳一端的单位矢量 b（GSE）。

    输入  imf : prepare_omni_hourly_imf 的表（time, Bx_gse, By_gse, Bz_gse）；index : 逐小时时间网格；smooth_hours : 尾随平均的小时数
    输出  b : 形状 (T, 3)，没有磁场数据的小时为 NaN
    做法：先对 B 做 3 小时尾随矢量平均（含当前小时，至少 2 个有效值），再归一化；
          两端里取与名义螺旋朝太阳方向 (cos45, -sin45, 0) 夹角小于 90 度的那一端。
    例：B = (-3, 3, 0) nT（远离太阳的扇区）-> b = (0.707, -0.707, 0)
    """
    field = imf.set_index("time").reindex(index)[["Bx_gse", "By_gse", "Bz_gse"]]
    # smooth_hours = 1 表示不做平均（check_field_aligned_contrast_robustness 的稳健性检验会换成 1 或 6 小时）
    smooth = field.rolling(smooth_hours, min_periods=min(2, smooth_hours)).mean().to_numpy(float)
    length = np.linalg.norm(smooth, axis=1)
    ok = np.isfinite(length) & (length > 0.5)                   # 平均后的场强太小（< 0.5 nT）时方向不可靠
    b = np.full(smooth.shape, np.nan)
    b[ok] = smooth[ok] / length[ok, None]
    flip = (b @ PARKER_SUNWARD) < 0
    b[flip] *= -1.0
    return b


def muon_geometry():
    """缪子各通道的渐近观测方向在 GEO 坐标的单位矢量。输出 (列名列表, 台站名数组, 形状 (C, 3) 的矢量)。"""
    with open(os.path.join(ROOT_DIR, "data", "proc", "gmdn_channel_geometry.json")) as f:
        channels = json.load(f)["channels"]
    names = list(channels)
    lat = np.radians([channels[n]["lat_asymp_deg"] for n in names])
    lon = np.radians([channels[n]["lon_asymp_degE"] for n in names])
    vectors = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=1)
    return names, np.array([channels[n]["station"] for n in names]), vectors


# ======================================================================
# 第 3-5、7 步：缪子
# ======================================================================
def weighted_group_mean(values, weights, member):
    """按行求"属于 member 的列"的加权平均。values、weights、member 形状都是 (T, C)。

    输出 (平均值 (T,), 权重和 (T,))；某一行没有成员时平均值为 NaN、权重和为 0。
    """
    w = np.where(member & np.isfinite(values), weights, 0.0)
    total = w.sum(axis=1)
    mean = np.where(total > 0, (w * np.nan_to_num(values)).sum(axis=1) / np.where(total > 0, total, 1.0), np.nan)
    return mean, total


def muon_losscone(residual, sigma, stations_of, view_gse, b):
    """缪子损失锥亏损、一阶各向异性沿磁场分量、按俯仰角分档的平均残差。

    输入
        residual, sigma : 形状 (T, C)，各通道残差与统计误差 [%]
        stations_of     : 形状 (C,)，每个通道属于哪个站
        view_gse        : 形状 (T, C, 3)，各通道观测方向（GSE 单位矢量）
        b               : 形状 (T, 3)，沿磁力线朝太阳的单位矢量
    输出 dict（每项形状 (T,)，分档那一项是 (T, 6)）
    """
    n_hours, n_channels = residual.shape
    weights = 1.0 / (sigma ** 2 + EXTRA_SIGMA_PCT ** 2)
    weights = np.where(np.isfinite(residual) & np.isfinite(weights), weights, 0.0)
    cos_alpha = np.einsum("tcj,tj->tc", view_gse, b)            # einsum：逐小时逐通道做点乘 v . b
    alpha = np.degrees(np.arccos(np.clip(cos_alpha, -1.0, 1.0)))
    inside = alpha <= CONE_DEG
    reference = (alpha >= REFERENCE_DEG[0]) & (alpha <= REFERENCE_DEG[1])

    # ---- 第 4 步：每个站内"锥内 - 参照带"，再各站加权平均 ----
    numerator, denominator, n_stations = np.zeros(n_hours), np.zeros(n_hours), np.zeros(n_hours)
    station_names = sorted(set(stations_of))
    centered = np.full(residual.shape, np.nan)                   # 每站减去本站加权平均后的残差（分档图用）
    for station in station_names:
        cols = np.where(stations_of == station)[0]
        r, w = residual[:, cols], weights[:, cols]
        mean_in, w_in = weighted_group_mean(r, w, inside[:, cols])
        mean_ref, w_ref = weighted_group_mean(r, w, reference[:, cols])
        usable = (w_in > 0) & (w_ref > 0)
        contrast = np.where(usable, mean_in - mean_ref, 0.0)
        inverse_variance = np.where(usable, 1.0 / (1.0 / np.where(w_in > 0, w_in, 1.0) + 1.0 / np.where(w_ref > 0, w_ref, 1.0)), 0.0)
        numerator += inverse_variance * contrast
        denominator += inverse_variance
        n_stations += usable
        station_mean, w_all = weighted_group_mean(r, w, np.ones(r.shape, bool))
        centered[:, cols] = np.where(w > 0, r - station_mean[:, None], np.nan)
    has = denominator > 0
    deficit = np.where(has, -numerator / np.where(has, denominator, 1.0), np.nan)       # 取负号：亏损为正
    deficit_error = np.where(has, 1.0 / np.sqrt(np.where(has, denominator, 1.0)), np.nan)

    # ---- 第 5 步：一阶各向异性 e_c = I0_station + v_c . xi，逐小时加权最小二乘 ----
    n_par = len(station_names) + 3
    xi = np.full((n_hours, 3), np.nan)
    n_fit_stations = np.zeros(n_hours)                          # 每小时参加一阶拟合的台站数（数据质量的控制量）
    station_columns = np.stack([(stations_of == s).astype(float) for s in station_names], axis=1)      # (C, n_station)
    for start in range(0, n_hours, 20000):                       # 分块算，免得一次占太多内存
        sl = slice(start, min(start + 20000, n_hours))
        design = np.concatenate([np.broadcast_to(station_columns, (sl.stop - sl.start,) + station_columns.shape),
                                 view_gse[sl]], axis=2)          # (t, C, n_station + 3)
        w = weights[sl]
        present = np.stack([(w[:, stations_of == s] > 0).sum(axis=1) for s in station_names], axis=1)   # 各站这一小时有几个通道
        # 一个站不足 5 个通道时，它的全部通道都不参加这一小时的拟合。
        # （旧写法只去掉了这个站的常数项，它剩下的通道仍然通过方向项进入拟合、却没有自己的常数项，会污染 xi）
        station_of_channel = np.array([station_names.index(s) for s in stations_of])     # 每个通道属于第几个站
        w = np.where(present[:, station_of_channel] >= 5, w, 0.0)                        # present[:, 下标] 把 (t, 站) 展开成 (t, 通道)
        normal = np.einsum("tc,tci,tcj->tij", w, design, design)
        right = np.einsum("tc,tci,tc->ti", w, design, np.nan_to_num(residual[sl]))
        for k in range(sl.stop - sl.start):
            active = present[k] >= 5                              # 一个站至少 5 个通道才参加拟合
            if active.sum() < 2 or not np.isfinite(b[start + k]).all():
                continue
            keep = np.r_[np.where(active)[0], len(station_names) + np.arange(3)]
            a_matrix = normal[k][np.ix_(keep, keep)]             # np.ix_：取出这些行与列组成的子矩阵
            if np.linalg.cond(a_matrix) > 1e6:
                continue
            xi[start + k] = np.linalg.solve(a_matrix, right[k][keep])[-3:]
            n_fit_stations[start + k] = active.sum()
    xi_par = np.einsum("tj,tj->t", xi, b)
    xi_perp_vector = xi - xi_par[:, None] * b
    out = {"D_mu": deficit, "D_mu_err": deficit_error, "n_mu_stations": n_stations, "xi_par": xi_par,
           "xi_perp": np.linalg.norm(xi_perp_vector, axis=1), "xi_amp": np.linalg.norm(xi, axis=1),
           "xi_vector": xi, "n_fit_stations": n_fit_stations}        # xi_vector：形状 (T, 3)，GSE 坐标的 (x, y, z) 分量 [%]

    # ---- 第 7 步：按俯仰角分档的平均残差（每站已减去本站平均）----
    binned = np.full((n_hours, len(PITCH_BIN_EDGES) - 1), np.nan)
    for j in range(len(PITCH_BIN_EDGES) - 1):
        member = (alpha >= PITCH_BIN_EDGES[j]) & (alpha < PITCH_BIN_EDGES[j + 1] + (1e-9 if j == len(PITCH_BIN_EDGES) - 2 else 0.0))
        binned[:, j], _ = weighted_group_mean(centered, weights, member)
    out["pitch_binned"] = binned
    out["alpha"] = alpha
    return out


# ======================================================================
# 第 6、7 步：中子监测器（黄道面内）
# ======================================================================
def neutron_losscone(index, b):
    """中子监测器的损失锥亏损 D_nm 与按俯仰角分档的平均残差（黄道面内）。

    残差 = 台站去趋势异常 a'_s 减去密度项 kappa_s * A0d（A0d 是只含密度项的拟合）。
    台站的观测方向：地方时角 = 世界时 + lambda_asy / 15（小时），在 GSE 黄道面内是 (cos H, sin H, 0)，H = 15 度 x (地方时 - 12)。
    输出 dict：D_nm (T,)、pitch_binned (T, 6)
    """
    anomalies = pd.read_parquet(os.path.join(PROC_DIR, "neutron_monitor_detrended_anomalies_hourly.parquet")).set_index("time")
    anomalies.index = pd.DatetimeIndex(anomalies.index)
    anomalies = anomalies.reindex(index)
    instrument = json.load(open(os.path.join(RESULTS_DIR, "instrument.json")))
    calibration = json.load(open(os.path.join(RESULTS_DIR, "neutron_monitor_diurnal_calibration.json")))["stations"]
    stations = [s for s in STATIONS if s in anomalies.columns]
    kappa = np.array([instrument["kappa"][s]["kappa"] for s in stations])
    sigma = np.array([instrument["station_noise_pct"][s] for s in stations])
    lam = np.array([calibration[s]["lambda_asy_degE"] for s in stations])
    a = anomalies[stations].to_numpy(float)
    ok = np.isfinite(a)
    density = np.where(ok, kappa * a, 0.0).sum(axis=1) / np.where(ok, kappa ** 2, 0.0).sum(axis=1).clip(1e-9)   # A0d
    residual = np.where(ok, a - kappa * density[:, None], np.nan)
    weights = np.where(ok, 1.0 / sigma ** 2, 0.0)
    hour_ut = index.hour.to_numpy() + 0.5
    local_angle = np.radians(15.0 * ((hour_ut[:, None] + lam[None, :] / 15.0) - 12.0))        # (T, S)
    view = np.stack([np.cos(local_angle), np.sin(local_angle)], axis=2)                        # 黄道面内的观测方向
    b_plane = b[:, :2] / np.linalg.norm(b[:, :2], axis=1).clip(1e-9)[:, None]                  # 磁力线在黄道面内的投影方向
    alpha = np.degrees(np.arccos(np.clip(np.einsum("tsj,tj->ts", view, b_plane), -1.0, 1.0)))
    usable_station = np.array([s not in POLAR_VIEWERS for s in stations])
    weights = weights * usable_station[None, :]
    network_mean, _ = weighted_group_mean(residual, weights, np.ones(residual.shape, bool))
    centered = np.where(weights > 0, residual - network_mean[:, None], np.nan)
    mean_in, w_in = weighted_group_mean(residual, weights, alpha <= CONE_DEG)
    mean_ref, w_ref = weighted_group_mean(residual, weights, (alpha >= REFERENCE_DEG[0]) & (alpha <= REFERENCE_DEG[1]))
    n_ref = ((weights > 0) & (alpha >= REFERENCE_DEG[0]) & (alpha <= REFERENCE_DEG[1])).sum(axis=1)
    usable = (w_in > 0) & (n_ref >= 2) & np.isfinite(b).all(axis=1)
    deficit = np.where(usable, -(mean_in - mean_ref), np.nan)
    binned = np.full((len(index), len(PITCH_BIN_EDGES) - 1), np.nan)
    for j in range(len(PITCH_BIN_EDGES) - 1):
        member = (alpha >= PITCH_BIN_EDGES[j]) & (alpha < PITCH_BIN_EDGES[j + 1] + (1e-9 if j == len(PITCH_BIN_EDGES) - 2 else 0.0))
        binned[:, j], _ = weighted_group_mean(centered, weights, member)
    return {"D_nm": deficit, "pitch_binned": binned}


def main():
    hourly = load_hourly()
    index = hourly.index
    imf = pd.read_parquet(os.path.join(ROOT_DIR, "data", "proc", "omni_imf_hourly.parquet"))
    imf["time"] = pd.DatetimeIndex(imf["time"])
    b = sunward_field_direction(imf, index)
    rotation = geo_to_gse_matrices(index + pd.Timedelta(minutes=30))

    # ---- 坐标变换的物理检验：太阳直射点（地理经度 = 15 度 x (12 - UT)，纬度 = 太阳赤纬）应当指向 GSE 的 +x ----
    test_time = pd.DatetimeIndex(["2015-03-20 12:00", "2015-06-21 06:00", "2015-12-21 18:00"], tz="UTC")
    r_test = geo_to_gse_matrices(test_time)
    for k, (declination, ut_hours) in enumerate(((0.0, 12.0), (23.44, 6.0), (-23.44, 18.0))):
        lon = np.radians(15.0 * (12.0 - ut_hours)); lat = np.radians(declination)
        subsolar = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
        x_component = float((r_test[k] @ subsolar)[0])
        assert x_component > 0.995, f"GEO -> GSE 变换不对：太阳直射点的 x 分量只有 {x_component:.3f}"

    names, stations_of, geo_vectors = muon_geometry()
    residual = pd.read_parquet(os.path.join(ROOT_DIR, "data", "proc", "gmdn_channel_residual.parquet")).set_index("time")
    sigma = pd.read_parquet(os.path.join(ROOT_DIR, "data", "proc", "gmdn_channel_sigma.parquet")).set_index("time")
    residual.index, sigma.index = pd.DatetimeIndex(residual.index), pd.DatetimeIndex(sigma.index)
    residual, sigma = residual.reindex(index)[names].to_numpy(float), sigma.reindex(index)[names].to_numpy(float)
    view_gse = np.einsum("tij,cj->tci", rotation, geo_vectors)          # 每小时把每个通道的方向转到 GSE
    muon = muon_losscone(residual, sigma, stations_of, view_gse, b)
    neutron = neutron_losscone(index, b)

    out = pd.DataFrame({"time": index, "D_mu": muon["D_mu"], "D_mu_err": muon["D_mu_err"], "n_mu_stations": muon["n_mu_stations"],
                        "xi_par": muon["xi_par"], "xi_perp": muon["xi_perp"], "xi_amp": muon["xi_amp"], "D_nm": neutron["D_nm"],
                        "field_ok": np.isfinite(b).all(axis=1).astype(float),
                        "xi_x": muon["xi_vector"][:, 0], "xi_y": muon["xi_vector"][:, 1], "xi_z": muon["xi_vector"][:, 2],
                        "n_fit_stations": muon["n_fit_stations"], "b_x": b[:, 0], "b_y": b[:, 1], "b_z": b[:, 2]})
    for j in range(len(PITCH_BIN_EDGES) - 1):
        out[f"pa_mu_{j}"] = muon["pitch_binned"][:, j]
        out[f"pa_nm_{j}"] = neutron["pitch_binned"][:, j]
    out.to_parquet(os.path.join(PROC_DIR, "muon_anisotropy_and_field_aligned_contrasts_hourly.parquet"), index=False)

    era = np.asarray((index >= pd.Timestamp("2006-03-01", tz="UTC")) & (index < pd.Timestamp("2026-01-01", tz="UTC")))
    quiet = era & (hourly["Dst"].to_numpy() > -30)
    inside_count = (muon["alpha"] <= CONE_DEG) & np.isfinite(residual)
    report = {"config": {"cone_deg": CONE_DEG, "reference_deg": list(REFERENCE_DEG), "field_smooth_h": FIELD_SMOOTH_H,
                         "extra_sigma_pct": EXTRA_SIGMA_PCT, "polar_viewers_excluded": list(POLAR_VIEWERS)},
              "coverage_2006_2025": {"D_mu": round(float(np.isfinite(muon["D_mu"][era]).mean()), 3),
                                     "xi_par": round(float(np.isfinite(muon["xi_par"][era]).mean()), 3),
                                     "D_nm": round(float(np.isfinite(neutron["D_nm"][era]).mean()), 3)},
              "quiet_time": {"D_mu_mean": round(float(np.nanmean(muon["D_mu"][quiet])), 4), "D_mu_std": round(float(np.nanstd(muon["D_mu"][quiet])), 4),
                             "D_mu_err_median": round(float(np.nanmedian(muon["D_mu_err"][quiet])), 4),
                             "xi_par_mean": round(float(np.nanmean(muon["xi_par"][quiet])), 4), "xi_par_std": round(float(np.nanstd(muon["xi_par"][quiet])), 4),
                             "D_nm_mean": round(float(np.nanmean(neutron["D_nm"][quiet])), 4), "D_nm_std": round(float(np.nanstd(neutron["D_nm"][quiet])), 4)},
              "median_channels_inside_cone": float(np.median(inside_count[era].sum(axis=1)))}
    # ---- 符号约定的检验：文献里有记录的损失锥事件（2006-12-14 14:14 UT 激波；Fushishita et al. 2010）。
    #      激波前 7 个小时（07-13 UT）里，俯仰角 0-30 度档的平均残差应当为负（亏损）----
    check_hours = pd.date_range("2006-12-14 07:00", "2006-12-14 13:00", freq="1h", tz="UTC")
    position = index.get_indexer(check_hours)                    # get_indexer：这些时刻在时间网格里的下标
    near_field = muon["pitch_binned"][position, 0]
    report["sign_check_2006_12_14"] = {"hours_ut": [int(h.hour) for h in check_hours], "bin_0_30_pct": [round(float(v), 3) for v in near_field],
                                       "n_negative": int((near_field < 0).sum()), "minimum_pct": round(float(np.nanmin(near_field)), 2)}
    assert report["sign_check_2006_12_14"]["n_negative"] >= 4, "2006-12-14 事件在激波前应当以亏损为主，符号约定可能反了"
    # ---- 拟合矢量的噪声随时段的变化：宁静小时里朝日分量 xi_x 的标准差 ----
    years = index.year.to_numpy()
    quiet_all = hourly["Dst"].to_numpy() > -30
    xi_x = muon["xi_vector"][:, 0]
    noise = lambda first, last: float(np.nanstd(xi_x[quiet_all & (years >= first) & (years <= last)]))
    report["xi_x_noise_pct"] = {"2011_2016": round(noise(2011, 2016), 4), "2023_2025": round(noise(2023, 2025), 4),
                                "ratio": round(noise(2023, 2025) / noise(2011, 2016), 3)}
    with open(os.path.join(ROOT_DIR, "data", "proc", "gmdn_channel_geometry.json")) as f:
        responses = [c["g_common"] for c in json.load(f)["channels"].values()]
    report["g_common_range"] = [round(min(responses), 2), round(max(responses), 2)]
    with open(os.path.join(RESULTS_DIR, "losscone_index.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1, ensure_ascii=False))
    print("已写出 muon_anisotropy_and_field_aligned_contrasts_hourly.parquet")


if __name__ == "__main__":
    main()
