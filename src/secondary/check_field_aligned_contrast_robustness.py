"""
check_field_aligned_contrast_robustness.py —— 缪子"沿磁力线朝太阳方向的盈余"是不是真信号：稳健性与安慰剂检验
======================================================================

背景
----
事先写定的假设是"激波到达前，朝太阳方向沿磁力线出现亏损（损失锥）"。
test_field_aligned_loss_cone_hypothesis 的结果方向相反：到达前 12 小时内是盈余（6 小时平均的 AUC 0.46，按亏损计分），24 小时以外消失。


本文件统一用"盈余"作正方向：
    E = (俯仰角 <= 45 度的通道平均) - (60-120 度的通道平均)  [%]，E = -D_mu（D_mu 是 fit_muon_anisotropy_and_field_aligned_contrasts 的亏损）
    AUC > 0.5 表示"到达前的 E 比参照时刻大"。

这个文件做什么
--------------
  第 1 步  重建各种变体的逐小时序列：锥角 30/45/60 度、背向太阳一端的锥（安慰剂）、名义帕克磁场（不用实测方向）、
           磁场平均 1/6 小时、去掉任一台站、只用一个台站
  第 2 步  与 test_field_aligned_loss_cone_hypothesis 相同的样本（孤立 5 天的激波，守卫 0-48 h），算每个变体的 AUC 与区间
  第 3 步  分样本重复：2006-2016 与 2017-2025 两个时段各自单独检验；ICME 相关与否；行星际磁场朝向/背向扇区
  第 4 步  混杂检查：到达前的磁场方向、场强、太阳风速度本身与参照时刻有没有差别；回归掉它们之后信号还在不在
  第 5 步  剂量关系：到达前的 E 与随后的激波强度（速度跳变、V|B| 最大值、福布什下降深度、最小 Dst）的秩相关；
           按 V|B| 三等分后各组的 AUC
  第 6 步  事件级分布：到达前与参照时刻的 E 的分位数、平均差、标准化效应量

提供的函数
----------
load_muon_inputs(index)                          读缪子残差、权重、台站归属、各小时的观测方向（GSE）
pitch_angle(view_gse, b)                         每小时每个通道的俯仰角 [度]
cone_excess(residual, weights, stations_of, alpha, cone, band, use_stations)   锥内减参照带（盈余为正）
build_variants(index)                            第 1 步：dict 变体名 -> 形状 (T,) 的逐小时序列
score_pairs(pairs, series, hours)                给配对表补上每个变体的窗口平均
subset_auc(scored, names, keep_events)           某一部分事件的 AUC 汇总
event_properties(arrays, shocks, all_times)      每个激波的强度量（第 5 步用）
main()

在工作包根目录运行
------------------
    python src/secondary/reproduce_directional_event_analyses.py --data data --raw-gmdn /本地/GMDN年表 --output 重算结果 --analysis all

产物
----
输出目录/losscone_checks.json
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from scipy import stats

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)
from analysis_core import (PROC_DIR, RESULTS_DIR, EPOCH, load_hourly, load_disturbances, prepare_arrays, build_pairs,
                     calendar_block_id, bootstrap_statistic, auc_from_scores)
import fit_muon_anisotropy_and_field_aligned_contrasts as index_module          # 复用坐标变换、磁场方向、通道几何
import test_field_aligned_loss_cone_hypothesis as event_module      # 复用窗口平均与 AUC 汇总
from analyze_forbush_decreases_and_storm_strength import build_event_table

ROOT_DIR = os.path.dirname(SRC_DIR)
GUARDS = event_module.SHORT_GUARDS                    # (0, 3, 6, 12, 24, 48) 小时
BANDS = event_module.BANDS_SHORT                      # 近 0-6 h、中 12-24 h、48 h
WINDOW_H = 6
N_BOOT = 2000
SPLIT = pd.Timestamp("2017-01-01", tz="UTC")          # 两个时段的分界（与全文的训练/检验分界相同）
BASE_CONE, BASE_BAND = (0.0, 45.0), (60.0, 120.0)
MUON_STATIONS = ("Nagoya", "Hobart", "Kuwait", "SaoMartinho")


# ======================================================================
# 第 1 步：各种变体的逐小时序列
# ======================================================================
def load_muon_inputs(index, residual_file="gmdn_channel_residual.parquet"):
    """读缪子通道残差并算好权重与观测方向。

    输入  index : 逐小时时间网格（DatetimeIndex，长度 T）
          residual_file : 残差文件名；"gmdn_channel_residual_unit.parquet" 是各通道响应都取 1 的稳健性变体
    输出  residual (T, C) [%]、weights (T, C)（= 1 / 方差，缺测处为 0）、stations_of (C,)、view_gse (T, C, 3)
    """
    names, stations_of, geo_vectors = index_module.muon_geometry()
    residual = pd.read_parquet(os.path.join(ROOT_DIR, "data", "proc", residual_file)).set_index("time")
    sigma = pd.read_parquet(os.path.join(ROOT_DIR, "data", "proc", "gmdn_channel_sigma.parquet")).set_index("time")
    residual.index, sigma.index = pd.DatetimeIndex(residual.index), pd.DatetimeIndex(sigma.index)
    residual = residual.reindex(index)[names].to_numpy(float)
    sigma = sigma.reindex(index)[names].to_numpy(float)
    weights = 1.0 / (sigma ** 2 + index_module.EXTRA_SIGMA_PCT ** 2)
    weights = np.where(np.isfinite(residual) & np.isfinite(weights), weights, 0.0)
    rotation = index_module.geo_to_gse_matrices(index + pd.Timedelta(minutes=30))
    view_gse = np.einsum("tij,cj->tci", rotation, geo_vectors)      # einsum：每小时把每个通道的方向从 GEO 转到 GSE
    return residual, weights, stations_of, view_gse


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
        mean_in, w_in = index_module.weighted_group_mean(residual[:, cols], weights[:, cols], inside[:, cols])
        mean_ref, w_ref = index_module.weighted_group_mean(residual[:, cols], weights[:, cols], reference[:, cols])
        usable = (w_in > 0) & (w_ref > 0)
        contrast = np.where(usable, mean_in - mean_ref, 0.0)
        inverse_variance = np.where(usable, 1.0 / (1.0 / np.where(w_in > 0, w_in, 1.0) + 1.0 / np.where(w_ref > 0, w_ref, 1.0)), 0.0)
        numerator += inverse_variance * contrast
        denominator += inverse_variance
    return np.where(denominator > 0, numerator / np.where(denominator > 0, denominator, 1.0), np.nan)


def build_variants(index):
    """第 1 步：所有变体的逐小时序列。

    输出
        series : dict 变体名 -> 形状 (T,) 的数组（盈余为正）
        fields : dict，混杂检查用的逐小时量：angle_to_parker [度]、radial_fraction（|b_x|）、b_x_sign（+1 朝向、-1 背向扇区）
    """
    residual, weights, stations_of, view_gse = load_muon_inputs(index)
    imf = pd.read_parquet(os.path.join(ROOT_DIR, "data", "proc", "omni_imf_hourly.parquet"))
    imf["time"] = pd.DatetimeIndex(imf["time"])
    b_measured = index_module.sunward_field_direction(imf, index)                       # 实测方向，3 小时平均（主分析）
    alpha = pitch_angle(view_gse, b_measured)
    series = {"base": cone_excess(residual, weights, stations_of, alpha)}

    # ---- 与 fit_muon_anisotropy_and_field_aligned_contrasts 存下来的 D_mu 对照：同样的定义应当逐小时相同（只差一个负号）----
    stored = pd.read_parquet(os.path.join(PROC_DIR, "muon_anisotropy_and_field_aligned_contrasts_hourly.parquet")).set_index("time")
    stored.index = pd.DatetimeIndex(stored.index)
    stored = stored.reindex(index)
    difference = np.nanmax(np.abs(series["base"] + stored["D_mu"].to_numpy(float)))
    assert difference < 1e-9, f"本文件重算的盈余与 fit_muon_anisotropy_and_field_aligned_contrasts 的亏损不一致（最大差 {difference:.2e}），检查锥角或权重定义"

    # ---- 锥角与参照带 ----
    series["cone30"] = cone_excess(residual, weights, stations_of, alpha, cone=(0.0, 30.0))
    series["cone60"] = cone_excess(residual, weights, stations_of, alpha, cone=(0.0, 60.0), band=(75.0, 120.0))
    series["band_75_105"] = cone_excess(residual, weights, stations_of, alpha, band=(75.0, 105.0))
    # ---- 安慰剂：背向太阳一端的锥。损失锥或激波反射粒子只来自朝太阳一端，这里不该有信号 ----
    series["placebo_antisunward"] = cone_excess(residual, weights, stations_of, alpha, cone=(135.0, 180.0))
    # ---- 磁场方向的定义 ----
    series["nominal_parker"] = cone_excess(residual, weights, stations_of, pitch_angle(view_gse, index_module.PARKER_SUNWARD))
    for hours in (1, 6):
        b_variant = index_module.sunward_field_direction(imf, index, smooth_hours=hours)
        series[f"field_{hours}h"] = cone_excess(residual, weights, stations_of, pitch_angle(view_gse, b_variant))
    # ---- 逐站 ----
    for station in MUON_STATIONS:
        others = tuple(s for s in MUON_STATIONS if s != station)
        series[f"drop_{station}"] = cone_excess(residual, weights, stations_of, alpha, use_stations=others)
        series[f"only_{station}"] = cone_excess(residual, weights, stations_of, alpha, use_stations=(station,))
    # ---- 一阶各向异性沿磁场的分量（另一种估计方法，来自 fit_muon_anisotropy_and_field_aligned_contrasts 的球谐拟合），以及按俯仰角分档的平均 ----
    series["xi_parallel"] = stored["xi_par"].to_numpy(float)
    for j in range(6):
        series[f"pitch_bin_{30 * j}_{30 * j + 30}"] = stored[f"pa_mu_{j}"].to_numpy(float)

    cos_to_parker = np.clip(b_measured @ index_module.PARKER_SUNWARD, -1.0, 1.0)        # @：逐小时点乘
    field = imf.set_index("time").reindex(index)
    fields = {"angle_to_parker": np.degrees(np.arccos(cos_to_parker)), "radial_fraction": np.abs(b_measured[:, 0]),
              "sector_sign": np.sign(field["Bx_gse"].rolling(6, min_periods=3).mean().to_numpy(float))}   # Bx > 0：磁场指向太阳（朝向扇区）
    return series, fields


# ======================================================================
# 第 2、3 步：打分与 AUC
# ======================================================================
def score_pairs(pairs, series, hours=WINDOW_H):
    """给配对表的每一行补上各序列在决策时刻之前 hours 小时的平均（列名 pos_<名>、neg_<名>）。

    输入  pairs : build_pairs 的输出；series : dict 名 -> (T,) 数组
    """
    out = pairs[["event_id", "tau", "k", "t_pos", "t_neg"]].copy()
    cache = {}

    def scores_at(t_reference, tau):
        key = (t_reference, tau)
        if key not in cache:
            t_decision = t_reference - pd.Timedelta(hours=int(tau))
            cache[key] = {name: event_module.window_mean(values, t_decision, hours) for name, values in series.items()}
        return cache[key]

    for side, column in (("pos", "t_pos"), ("neg", "t_neg")):
        rows = [scores_at(t, tau) for t, tau in zip(out[column], out["tau"])]
        for name in series:
            out[f"{side}_{name}"] = [r[name] for r in rows]
    return out


def subset_auc(scored, names, keep_events=None, n_boot=N_BOOT):
    """某一部分事件的 AUC 汇总（各守卫、近/中/48 h 三段、近 - 48 h）。

    输入  keep_events : 要保留的 event_id 集合；None = 全部
    输出  dict 名 -> event_module.band_summary 的条目，外加 "n_events"
    """
    part = scored if keep_events is None else scored[scored["event_id"].isin(keep_events)]
    summary = event_module.band_summary(part, names, BANDS, n_boot=n_boot)
    for name in names:
        summary[name]["n_events"] = int(part["event_id"].nunique())
    return summary


def short(entry):
    """把一个 AUC 条目压成一行字符串：近段 AUC [区间]，48 h，近 - 48 h。"""
    near, day2, diff = entry["near_0to6h"], entry["day2_48h"], entry["near_minus_last"]
    return (f"近 {near['value']:.3f} [{near['ci95'][0]:.3f}, {near['ci95'][1]:.3f}]  48h {day2['value']:.3f}  "
            f"近-48h {diff['value']:+.3f} [{diff['ci95'][0]:+.3f}, {diff['ci95'][1]:+.3f}]")


# ======================================================================
# 第 5 步：激波强度
# ======================================================================
def event_properties(arrays, shocks, all_times):
    """每个激波的强度量。

    输出 DataFrame：t_arr、is_icme、min_dst [nT]、fd_depth [%]、vb_max [mV/m]（来自 analyze_forbush_decreases_and_storm_strength.build_event_table），
                    以及 speed_jump = 到达后 1-6 h 的平均速度 - 到达前 6 h 的平均速度 [km/s]
    """
    table = build_event_table(arrays, shocks, all_times)
    jumps = []
    for t_arrival in table["t_arr"]:
        i = int(np.floor((t_arrival - EPOCH) / pd.Timedelta(hours=1)))
        before, after = arrays["V"][i - 6:i], arrays["V"][i + 1:i + 7]
        enough = np.isfinite(before).sum() >= 3 and np.isfinite(after).sum() >= 3
        jumps.append(float(np.nanmean(after) - np.nanmean(before)) if enough else np.nan)
    table["speed_jump"] = jumps
    return table[["t_arr", "is_icme", "min_dst", "fd_depth", "vb_max", "speed_jump"]]


def spearman_with_interval(x, y, blocks, n_boot=N_BOOT):
    """斯皮尔曼秩相关与 27 天块自助法区间。输入 x, y, blocks 形状 (n,)。输出 {"rho", "ci95", "n"}。"""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, blocks = x[ok], y[ok], blocks[ok]
    rho = float(stats.spearmanr(x, y)[0])
    boot = bootstrap_statistic(lambda idx: stats.spearmanr(x[idx], y[idx])[0], blocks, n_boot=n_boot)
    return {"rho": round(rho, 3), "ci95": [round(float(np.nanpercentile(boot, 2.5)), 3), round(float(np.nanpercentile(boot, 97.5)), 3)], "n": int(ok.sum())}


def main():
    hourly = load_hourly()
    arrays = prepare_arrays(hourly)
    shocks, interfaces, all_times = load_disturbances()
    in_era = (shocks["time"] >= event_module.GMDN_START) & (shocks["time"] < event_module.GMDN_END)
    shocks_era = shocks[in_era].reset_index(drop=True)

    # ---- 第 1 步 ----
    series, fields = build_variants(hourly.index)
    variant_names = list(series)
    extra = dict(fields)
    extra["B_field"] = hourly["B"].to_numpy(float)
    extra["V_wind"] = hourly["V"].to_numpy(float)
    print(f"第 1 步完成：{len(variant_names)} 个变体", flush=True)

    # ---- 第 2 步：与 test_field_aligned_loss_cone_hypothesis 相同的样本 ----
    pairs, census = build_pairs(arrays, list(shocks_era["time"]), all_times, guards=GUARDS, isolation_days=5)
    scored = score_pairs(pairs, {**series, **extra})
    out = {"config": {"window_h": WINDOW_H, "guards": list(GUARDS), "n_boot": N_BOOT, "sign": "excess positive; AUC > 0.5 = larger before arrivals",
                      "base": {"cone": list(BASE_CONE), "band": list(BASE_BAND), "field": "measured, 3-h trailing mean"}},
           "n_events": int(pairs["event_id"].nunique()), "census": census}
    out["variants"] = subset_auc(scored, variant_names)
    print(f"== 第 2 步：变体（{out['n_events']} 个孤立激波）")
    for name in variant_names:
        print(f"   {name:22s} {short(out['variants'][name])}", flush=True)

    # ---- 第 3 步：分样本重复 ----
    events = scored[(scored["tau"] == 0) & (scored["k"] == 0)][["event_id", "t_pos", "pos_sector_sign"]].copy()
    icme_times = set(shocks_era.loc[shocks_era["is_icme"], "time"])
    events["is_icme"] = [t in icme_times for t in events["t_pos"]]
    subsets = {"period_2006_2016": events["t_pos"] < SPLIT, "period_2017_2025": events["t_pos"] >= SPLIT,
               "icme_associated": events["is_icme"], "not_icme": ~events["is_icme"],
               "sector_toward": events["pos_sector_sign"] > 0, "sector_away": events["pos_sector_sign"] < 0}
    out["subsets"] = {}
    print("== 第 3 步：分样本（基准定义、一阶沿场分量、0-30 度档）")
    for label, mask in subsets.items():
        keep = set(events.loc[mask, "event_id"])
        summary = subset_auc(scored, ["base", "xi_parallel", "pitch_bin_0_30", "placebo_antisunward"], keep)
        out["subsets"][label] = summary
        print(f"   {label:18s} n={len(keep):3d}  base {short(summary['base'])}", flush=True)
        print(f"   {'':18s}        xi   {short(summary['xi_parallel'])}", flush=True)

    # ---- 第 4 步：混杂检查 ----
    confounders = ["angle_to_parker", "radial_fraction", "B_field", "V_wind"]
    out["confounders"] = subset_auc(scored, confounders)
    print("== 第 4 步：到达前的磁场方向、场强、风速本身与参照时刻有没有差别（AUC 应接近 0.5）")
    for name in confounders:
        print(f"   {name:18s} {short(out['confounders'][name])}", flush=True)
    # 用参照时刻的样本拟合 E 对这些量的线性关系，再从到达前与参照两边都减掉
    design_neg = np.column_stack([np.ones(len(scored))] + [scored["neg_" + c].to_numpy(float) for c in confounders])
    design_pos = np.column_stack([np.ones(len(scored))] + [scored["pos_" + c].to_numpy(float) for c in confounders])
    target = scored["neg_base"].to_numpy(float)
    ok = np.isfinite(design_neg).all(axis=1) & np.isfinite(target)
    coefficients = np.linalg.lstsq(design_neg[ok], target[ok], rcond=None)[0]           # 最小二乘：E = c0 + c1*角度 + ...
    adjusted = scored[["event_id", "tau", "k", "t_pos", "t_neg"]].copy()
    adjusted["pos_adjusted"] = scored["pos_base"].to_numpy(float) - design_pos @ coefficients    # @：矩阵乘向量
    adjusted["neg_adjusted"] = scored["neg_base"].to_numpy(float) - design_neg @ coefficients
    out["adjusted_for_confounders"] = subset_auc(adjusted, ["adjusted"])["adjusted"]
    out["adjusted_for_confounders"]["coefficients"] = dict(zip(["intercept"] + confounders, [float(c) for c in coefficients]))
    print(f"   回归掉这些量之后   {short(out['adjusted_for_confounders'])}", flush=True)

    # ---- 第 5 步：剂量关系 ----
    properties = event_properties(arrays, shocks_era, all_times)
    at_arrival = scored[(scored["tau"] == 0) & (scored["k"] == 0)][["event_id", "t_pos", "pos_base", "pos_xi_parallel", "pos_pitch_bin_0_30"]]
    merged = at_arrival.merge(properties, left_on="t_pos", right_on="t_arr", how="left")
    blocks = calendar_block_id(merged["t_pos"])
    out["dose_response"] = {}
    print("== 第 5 步：到达前 6 小时的盈余 与 随后的激波强度（斯皮尔曼秩相关）")
    for strength in ("speed_jump", "vb_max", "fd_depth", "min_dst"):
        entry = spearman_with_interval(merged["pos_base"].to_numpy(float), merged[strength].to_numpy(float), blocks)
        out["dose_response"][strength] = entry
        print(f"   盈余 与 {strength:10s} rho = {entry['rho']:+.3f} {entry['ci95']} (n = {entry['n']})", flush=True)
    # 按 V|B| 最大值三等分，各组单独算 AUC
    finite = merged[np.isfinite(merged["vb_max"])]
    edges = np.quantile(finite["vb_max"], [1 / 3, 2 / 3])
    out["by_strength_tercile"] = {"vb_max_edges_mV_per_m": [round(float(e), 2) for e in edges]}
    for label, mask in (("weak", finite["vb_max"] <= edges[0]), ("medium", (finite["vb_max"] > edges[0]) & (finite["vb_max"] <= edges[1])),
                        ("strong", finite["vb_max"] > edges[1])):
        keep = set(finite.loc[mask, "event_id"])
        summary = subset_auc(scored, ["base", "xi_parallel"], keep)
        out["by_strength_tercile"][label] = summary
        print(f"   V|B| {label:6s} n={len(keep):3d}  base {short(summary['base'])}", flush=True)

    # ---- 第 6 步：事件级分布（守卫 0）----
    at_zero = scored[scored["tau"] == 0]
    positive = at_zero[at_zero["k"] == 0]["pos_base"].to_numpy(float)
    negative = at_zero["neg_base"].to_numpy(float)
    positive, negative = positive[np.isfinite(positive)], negative[np.isfinite(negative)]
    pooled_std = float(np.sqrt(0.5 * (positive.var() + negative.var())))
    quantiles = (10, 25, 50, 75, 90)
    out["distribution_tau0"] = {
        "n_pos": len(positive), "n_neg": len(negative),
        "mean_pos": round(float(positive.mean()), 4), "mean_neg": round(float(negative.mean()), 4),
        "std_pos": round(float(positive.std()), 4), "std_neg": round(float(negative.std()), 4),
        "standardized_difference": round(float((positive.mean() - negative.mean()) / pooled_std), 3),
        "quantiles_pct": list(quantiles),
        "pos_quantiles": [round(float(q), 4) for q in np.percentile(positive, quantiles)],
        "neg_quantiles": [round(float(q), 4) for q in np.percentile(negative, quantiles)],
        "fraction_positive_excess_pos": round(float((positive > 0).mean()), 3),
        "fraction_positive_excess_neg": round(float((negative > 0).mean()), 3)}
    d = out["distribution_tau0"]
    print(f"== 第 6 步：守卫 0 的 6 小时盈余：到达前 {d['mean_pos']:+.4f}%（标准差 {d['std_pos']:.4f}），参照 {d['mean_neg']:+.4f}%（{d['std_neg']:.4f}），"
          f"标准化差 {d['standardized_difference']:+.3f}")
    print(f"   分位数 {quantiles}：到达前 {d['pos_quantiles']}；参照 {d['neg_quantiles']}")

    with open(os.path.join(RESULTS_DIR, "losscone_checks.json"), "w") as f:
        json.dump(out, f, indent=1, default=str)
    print("已写出 losscone_checks.json")


if __name__ == "__main__":
    main()
