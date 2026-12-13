"""
analyze_sunward_muon_contrast.py —— 缪子各向异性矢量在激波到达前怎样变化：发现期筛选、验证期检验、稳健性
======================================================================

背景
----
事先写定的假设（沿磁力线朝太阳方向出现亏损）没有得到支持（test_field_aligned_loss_cone_hypothesis、check_field_aligned_contrast_robustness）。这里换一种不预设方向的做法，
把 2006-2025 年按 2017-01-01 分成两半（与全文的训练/检验分界相同）：
    发现期 2006-2016：把缪子各向异性矢量的各个分量都看一遍，挑出到达前有变化的量；
    验证期 2017-2025：只检验发现期挑出来的量，方向也按发现期定（单侧）。
两半的事件互不重叠，所以验证期的结果不受"挑选"影响。

量的定义（都取决策时刻之前 6 个完整小时的平均；矢量 xi 是"粒子从哪个方向多来"，GSE 坐标，单位 %）
    xi_x      朝太阳方向的分量（x 指向太阳）      xi_y  朝黄昏方向      xi_z  朝黄道北
    amp       逐小时幅度 |xi| 的平均              perp_amp  垂直于实测磁场的分量的幅度
    xi_par    沿实测磁场、朝太阳一端的分量
    E_field   锥内减参照带（以实测磁场朝太阳一端为轴，check_field_aligned_contrast_robustness 的基准量）
    E_sun     锥内减参照带（以日地连线朝太阳方向为轴）—— xi_x 的"不做拟合"版本，可以逐站计算
    nm_c12    中子监测器一阶谐波朝太阳（地方时 12 点）的分量    nm_c18  朝黄昏（18 点）的分量    nm_A1  幅度

这个文件做什么
--------------
  第 1 步  重建各量的逐小时序列
  第 2 步  发现期筛选表：孤立 5 天的激波，各守卫的 AUC（不算区间，只用来挑选）
  第 3 步  验证期检验：按固定规则从发现期挑出的量（近段平均 AUC 偏离 0.5 不少于 0.05；方向按发现期定）在 2017-2025 年的 AUC 与区间
  第 4 步  合并两期的估计；ICME 相关与否；孤立 7 天的长守卫（到 144 h）；流界面（对照）
  第 5 步  xi_x 的稳健性：逐站（用 E_sun）、回归掉太阳风速度与场强、事件级分布
  第 6 步  叠加历元（到达前 96 h 到后 24 h）：各分量"到达事件 减 匹配参照"的平均，画图用

提供的函数
----------
build_series(hourly)                       第 1 步
screening_table(scored, names, keep)       第 2 步：各守卫的 AUC（点估计）
select_candidates(screening, names)        第 2 步：按固定规则挑候选量
epoch_profile(series, pairs, names)        第 6 步（逐小时）
epoch_profile_binned(series, pairs, names) 第 6 步（6 小时分档）
main()

在工作包根目录运行
------------------
    python src/secondary/reproduce_directional_event_analyses.py --data data --raw-gmdn /本地/GMDN年表 --output 重算结果 --analysis events

产物
----
输出目录/sunward_muon_contrast_results.json
输出目录/sunward_muon_contrast_epoch_hourly.csv       逐小时的叠加历元
输出目录/sunward_muon_contrast_epoch_6h_bins.csv        按 6 小时分档的叠加历元（画图用，标准误来自事件之间的散布）
临时小时表目录/muon_sunward_and_antisunward_contrasts_hourly.parquet     逐小时的 E_sun、E_antisun（预报检验与画图用）
"""
import os
import sys
import json
import numpy as np
import pandas as pd

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)
from analysis_core import (PROC_DIR, RESULTS_DIR, EPOCH, load_hourly, load_disturbances, prepare_arrays, build_pairs,
                     pairs_to_matrices, auc_from_scores)
import fit_muon_anisotropy_and_field_aligned_contrasts as index_module
import test_field_aligned_loss_cone_hypothesis as event_module
import check_field_aligned_contrast_robustness as checks

ROOT_DIR = os.path.dirname(SRC_DIR)
SPLIT = pd.Timestamp("2017-01-01", tz="UTC")
SHORT_GUARDS, LONG_GUARDS = event_module.SHORT_GUARDS, event_module.LONG_GUARDS
BANDS_SHORT, BANDS_LONG = event_module.BANDS_SHORT, event_module.BANDS_LONG
SCREENED = ["xi_x", "xi_y", "xi_z", "amp", "perp_amp", "xi_par", "E_field", "E_sun", "nm_c12", "nm_c18", "nm_A1"]
MUON_SCREENED = ["xi_x", "xi_y", "xi_z", "amp", "perp_amp", "xi_par", "E_field", "E_sun"]
SELECTION_MARGIN = 0.05                                   # 挑选规则：发现期近段（守卫 0、3、6 h）平均 AUC 偏离 0.5 至少这么多
SUN_DIRECTION = np.array([1.0, 0.0, 0.0])                 # GSE 的 x 轴：从地球指向太阳
EPOCH_HOURS = np.arange(-96, 25)
N_BOOT = 2000


# ======================================================================
# 第 1 步
# ======================================================================
def build_series(hourly):
    """各量的逐小时序列。输出 dict 名 -> 形状 (T,) 的数组；另含逐站的 E_sun 变体（drop_<站>、only_<站>）。"""
    index = hourly.index
    stored = pd.read_parquet(os.path.join(PROC_DIR, "muon_anisotropy_and_field_aligned_contrasts_hourly.parquet")).set_index("time")
    stored.index = pd.DatetimeIndex(stored.index)
    assert stored.index.equals(index), "损失锥表与逐小时总表的时间网格不一致"
    good = hourly["valid"] > 0.5
    series = {"xi_x": stored["xi_x"].to_numpy(float), "xi_y": stored["xi_y"].to_numpy(float), "xi_z": stored["xi_z"].to_numpy(float),
              "amp": stored["xi_amp"].to_numpy(float), "perp_amp": stored["xi_perp"].to_numpy(float),
              "xi_par": stored["xi_par"].to_numpy(float), "E_field": -stored["D_mu"].to_numpy(float),
              "nm_c12": hourly["A_c12"].where(good).to_numpy(float), "nm_c18": hourly["A_c18"].where(good).to_numpy(float),
              "nm_A1": hourly["A1"].where(good).to_numpy(float),
              "V_wind": hourly["V"].to_numpy(float), "B_field": hourly["B"].to_numpy(float)}
    # ---- 以太阳方向为轴的锥：各通道观测方向与 +x 的夹角 ----
    residual, weights, stations_of, view_gse = checks.load_muon_inputs(index)
    angle_to_sun = checks.pitch_angle(view_gse, SUN_DIRECTION)
    series["E_sun"] = checks.cone_excess(residual, weights, stations_of, angle_to_sun)
    for station in checks.MUON_STATIONS:
        others = tuple(s for s in checks.MUON_STATIONS if s != station)
        series[f"E_sun_drop_{station}"] = checks.cone_excess(residual, weights, stations_of, angle_to_sun, use_stations=others)
        series[f"E_sun_only_{station}"] = checks.cone_excess(residual, weights, stations_of, angle_to_sun, use_stations=(station,))
    # 锥角与参照带的变体（稳健性；基准是锥 <= 45 度、参照带 60-120 度）
    series["E_sun_cone30"] = checks.cone_excess(residual, weights, stations_of, angle_to_sun, cone=(0.0, 30.0))
    series["E_sun_cone60"] = checks.cone_excess(residual, weights, stations_of, angle_to_sun, cone=(0.0, 60.0), band=(75.0, 120.0))
    series["E_sun_band75to105"] = checks.cone_excess(residual, weights, stations_of, angle_to_sun, band=(75.0, 105.0))
    # 各通道对公共项的响应都取 1（不用标定的 g_c）时的 E_sun：检验结果是否依赖 g_c 的标定
    residual_unit, weights_unit, _, _ = checks.load_muon_inputs(index, residual_file="gmdn_channel_residual_unit.parquet")
    series["E_sun_unit"] = checks.cone_excess(residual_unit, weights_unit, stations_of, angle_to_sun)
    series["E_sun_unit_drop_SaoMartinho"] = checks.cone_excess(residual_unit, weights_unit, stations_of, angle_to_sun,
                                                               use_stations=tuple(s for s in checks.MUON_STATIONS if s != "SaoMartinho"))
    series["E_sun_unit_only_SaoMartinho"] = checks.cone_excess(residual_unit, weights_unit, stations_of, angle_to_sun,
                                                               use_stations=("SaoMartinho",))
    del residual_unit, weights_unit
    # 安慰剂：背向太阳的锥（夹角 >= 135 度）。如果信号是一阶的（整体流动），这里应当是相反的符号
    series["E_antisun"] = checks.cone_excess(residual, weights, stations_of, angle_to_sun, cone=(135.0, 180.0))
    return series


# ======================================================================
# 第 2 步
# ======================================================================
def screening_table(scored, names, keep, guards):
    """各量在各守卫的 AUC（点估计）。输入 keep : event_id 集合。输出 dict 名 -> {守卫: AUC}。"""
    part = scored[scored["event_id"].isin(keep)]
    table = {}
    for name in names:
        table[name] = {}
        for tau in guards:
            positive, negative, _ = pairs_to_matrices(part[part["tau"] == tau], name)
            table[name][str(tau)] = round(auc_from_scores(positive, negative), 4)
    return table


# ======================================================================
# 第 6 步
# ======================================================================
def epoch_profile(series, pairs, names):
    """叠加历元：每个相对小时上，到达事件的平均 减 匹配参照时刻的平均。

    输入  pairs : 守卫 0 的配对行（每行一个 事件-参照 组合）
    输出  DataFrame：hour、quantity、difference、standard_error、n_events
          standard_error = sqrt(事件平均的标准误^2 + 参照平均的标准误^2)（各小时独立估计，只作图上的参考）
    """
    event_times = pairs.drop_duplicates("event_id")["t_pos"]
    reference_times = pairs["t_neg"]

    def stack(times, values):
        base = np.floor(((pd.DatetimeIndex(times) - EPOCH) / pd.Timedelta(hours=1)).to_numpy()).astype(int)
        rows = np.clip(base[:, None] + EPOCH_HOURS[None, :], 0, len(values) - 1)      # (事件数, 相对小时数) 的下标表
        return values[rows]

    rows = []
    for name in names:
        event, reference = stack(event_times, series[name]), stack(reference_times, series[name])
        for j, hour in enumerate(EPOCH_HOURS):
            e, r = event[:, j], reference[:, j]
            e, r = e[np.isfinite(e)], r[np.isfinite(r)]
            rows.append({"hour": int(hour), "quantity": name, "difference": float(e.mean() - r.mean()),
                         "standard_error": float(np.sqrt(e.var() / len(e) + r.var() / len(r))), "n_events": int(len(e))})
    return pd.DataFrame(rows)


def epoch_profile_binned(series, pairs, names, bin_hours=6, first_hour=-96, last_hour=24):
    """按 bin_hours 小时分档的叠加历元：先对每个事件（每个参照时刻）在档内取平均，再在事件之间取平均。

    输入  pairs : 守卫 0 的配对行；bin_hours : 档宽 [h]
    输出  DataFrame：bin_start（档的起点，相对到达的小时）、quantity、event_mean、reference_mean、difference、
                     standard_error（= sqrt(事件平均的标准误^2 + 参照平均的标准误^2)，来自事件之间的散布）、n_events
    一个档里有效小时不到一半的事件不计入。
    例：bin_hours = 6 -> 档 [-6, 0) 是到达前最后 6 个小时
    """
    event_times = pairs.drop_duplicates("event_id")["t_pos"]
    reference_times = pairs["t_neg"]
    starts = np.arange(first_hour, last_hour, bin_hours)

    def bin_means(times, values):
        base = np.floor(((pd.DatetimeIndex(times) - EPOCH) / pd.Timedelta(hours=1)).to_numpy()).astype(int)
        out = np.full((len(base), len(starts)), np.nan)
        for j, start in enumerate(starts):
            rows = np.clip(base[:, None] + (start + np.arange(bin_hours))[None, :], 0, len(values) - 1)
            block = values[rows]                                  # (事件数, bin_hours)
            enough = np.isfinite(block).sum(axis=1) >= bin_hours / 2
            out[enough, j] = np.nanmean(block[enough], axis=1)
        return out

    rows = []
    for name in names:
        event, reference = bin_means(event_times, series[name]), bin_means(reference_times, series[name])
        for j, start in enumerate(starts):
            e, r = event[:, j], reference[:, j]
            e, r = e[np.isfinite(e)], r[np.isfinite(r)]
            rows.append({"bin_start": int(start), "quantity": name, "event_mean": float(e.mean()), "reference_mean": float(r.mean()),
                         "difference": float(e.mean() - r.mean()),
                         "standard_error": float(np.sqrt(e.var(ddof=1) / len(e) + r.var(ddof=1) / len(r))), "n_events": int(len(e))})
    return pd.DataFrame(rows)


def select_candidates(screening, names, margin=SELECTION_MARGIN):
    """按固定规则从发现期筛选表里挑候选量。

    输入  screening : screening_table 的输出；names : 参加挑选的量
    输出  dict 量名 -> 方向（+1 = 到达前偏大，-1 = 偏小）；只含"近段平均 AUC 偏离 0.5 不少于 margin"的量
    例：近段 AUC = (0.64, 0.65, 0.66) -> 平均 0.65，入选，方向 +1；(0.51, 0.54, 0.51) -> 平均 0.52，不入选
    """
    chosen = {}
    for name in names:
        near_mean = float(np.mean([screening[name][str(tau)] for tau in (0, 3, 6)]))
        if abs(near_mean - 0.5) >= margin:
            chosen[name] = +1 if near_mean > 0.5 else -1
    return chosen


def near_entry(summary, name):
    """从 AUC 汇总里取出近段（0-6 h）与逐守卫的值，便于打印。"""
    e = summary[name]
    by_guard = " ".join(f"{g}:{v['value']:.3f}" for g, v in e["by_guard"].items())
    return f"近 {e['near_0to6h']['value']:.3f} [{e['near_0to6h']['ci95'][0]:.3f}, {e['near_0to6h']['ci95'][1]:.3f}]  逐守卫 {by_guard}"


def main():
    hourly = load_hourly()
    arrays = prepare_arrays(hourly)
    shocks, interfaces, all_times = load_disturbances()
    in_era = lambda t: (t >= event_module.GMDN_START) & (t < event_module.GMDN_END)
    shocks_era = shocks[in_era(shocks["time"])].reset_index(drop=True)
    icme_times = set(shocks_era.loc[shocks_era["is_icme"], "time"])

    # ---- 第 1 步 ----
    series = build_series(hourly)
    pd.DataFrame({"time": hourly.index, "E_sun": series["E_sun"], "E_antisun": series["E_antisun"]}).to_parquet(
        os.path.join(PROC_DIR, "muon_sunward_and_antisunward_contrasts_hourly.parquet"), index=False)
    print(f"第 1 步完成：{len(series)} 个序列；已写出 muon_sunward_and_antisunward_contrasts_hourly.parquet", flush=True)

    # ---- 样本：孤立 5 天的激波（与 test_field_aligned_loss_cone_hypothesis、check_field_aligned_contrast_robustness 相同）----
    pairs, census = build_pairs(arrays, list(shocks_era["time"]), all_times, guards=SHORT_GUARDS, isolation_days=5)
    scored = checks.score_pairs(pairs, series)
    events = scored[(scored["tau"] == 0) & (scored["k"] == 0)][["event_id", "t_pos"]].copy()
    events["is_icme"] = [t in icme_times for t in events["t_pos"]]
    discovery = set(events.loc[events["t_pos"] < SPLIT, "event_id"])
    validation = set(events.loc[events["t_pos"] >= SPLIT, "event_id"])
    icme, not_icme = set(events.loc[events["is_icme"], "event_id"]), set(events.loc[~events["is_icme"], "event_id"])
    out = {"config": {"split": str(SPLIT.date()), "window_h": 6, "n_boot": N_BOOT, "screened": SCREENED, "selection_margin": SELECTION_MARGIN},
           "n_events": {"all": len(events), "discovery": len(discovery), "validation": len(validation), "icme": len(icme),
                        "discovery_icme": len(discovery & icme), "validation_icme": len(validation & icme)}}
    print("事件数", out["n_events"], flush=True)

    # ---- 第 2 步：发现期筛选 ----
    out["discovery_screening"] = screening_table(scored, SCREENED, discovery, SHORT_GUARDS)
    print("== 第 2 步：发现期 2006-2016 筛选（AUC，逐守卫）")
    for name in SCREENED:
        print(f"   {name:9s} " + "  ".join(f"{g}:{v:.3f}" for g, v in out["discovery_screening"][name].items()), flush=True)

    candidates = select_candidates(out["discovery_screening"], MUON_SCREENED)
    out["candidates"] = candidates
    print(f"   按规则（近段平均 AUC 偏离 0.5 不少于 {SELECTION_MARGIN}）入选的缪子量：{candidates}", flush=True)
    assert "E_sun" in candidates and "xi_x" in candidates, "发现期筛选结果与此前不同，检查数据或配对的随机种子"

    # ---- 第 3 步：验证期检验 ----
    names = list(candidates)
    signed = scored.copy()
    for name, sign in candidates.items():                       # 方向按发现期定：统一成"AUC > 0.5 = 与发现期同向"
        signed["pos_" + name] *= sign
        signed["neg_" + name] *= sign
    controls = [c for c in ["xi_y", "xi_z", "xi_par", "E_field", "nm_c12", "nm_c18", "nm_A1", "E_antisun"] if c not in candidates]
    out["validation"] = checks.subset_auc(signed, names + controls, validation, n_boot=N_BOOT)
    out["discovery"] = checks.subset_auc(signed, names + controls, discovery, n_boot=N_BOOT)
    print("== 第 3 步：验证期 2017-2025（发现期挑出的量；p = 自助分布中近段 AUC <= 0.5 的比例）")
    for name in names + controls:
        e = out["validation"][name]
        print(f"   {name:9s} {near_entry(out['validation'], name)}  p = {e['p_near_above_half']:.4f}  "
              f"近-48h {e['near_minus_last']['value']:+.3f} {e['near_minus_last']['ci95']}", flush=True)

    # ---- 第 4 步：合并、分类、长守卫、流界面 ----
    out["pooled"] = checks.subset_auc(signed, names + controls, None, n_boot=N_BOOT)
    out["icme"] = checks.subset_auc(signed, names + controls, icme, n_boot=N_BOOT)
    out["not_icme"] = checks.subset_auc(signed, names + controls, not_icme, n_boot=N_BOOT)
    out["validation_icme"] = checks.subset_auc(signed, names, validation & icme, n_boot=N_BOOT)
    out["discovery_icme"] = checks.subset_auc(signed, names, discovery & icme, n_boot=N_BOOT)
    print("== 第 4 步")
    for label in ("pooled", "icme", "not_icme", "discovery_icme", "validation_icme"):
        for name in names:
            print(f"   {label:16s} {name:8s} {near_entry(out[label], name)}", flush=True)
    interface_times = interfaces.loc[in_era(interfaces["time"]), "time"]
    icme_era_times = shocks_era.loc[shocks_era["is_icme"], "time"]
    for label, times, isolation_days, guards, bands in (("iso7_shocks", shocks_era["time"], 7, LONG_GUARDS, BANDS_LONG),
                                                         ("iso7_icme", icme_era_times, 7, LONG_GUARDS, BANDS_LONG),
                                                         ("iso5_interfaces", interface_times, 5, SHORT_GUARDS, BANDS_SHORT),
                                                         ("iso7_interfaces", interface_times, 7, LONG_GUARDS, BANDS_LONG)):
        other_pairs, _ = build_pairs(arrays, list(times), all_times, guards=guards, isolation_days=isolation_days)
        other_scored = checks.score_pairs(other_pairs, {k: series[k] for k in names + ["nm_c12", "nm_A1"]})
        summary = event_module.band_summary(other_scored, names + ["nm_c12", "nm_A1"], bands, n_boot=N_BOOT)
        out[label] = {"n_events": int(other_pairs["event_id"].nunique()), "scores": summary}
        for name in names + ["nm_c12", "nm_A1"]:
            e = summary[name]
            last = list(bands)[-1]
            print(f"   {label:16s} {name:8s} 近 {e['near_0to6h']['value']:.3f} {e['near_0to6h']['ci95']}  {last} {e[last]['value']:.3f} {e[last]['ci95']}  "
                  f"近-远 {e['near_minus_last']['value']:+.3f} {e['near_minus_last']['ci95']}  逐守卫 " +
                  " ".join(f"{g}:{v['value']:.3f}" for g, v in e["by_guard"].items()), flush=True)

    # ---- 第 5 步：稳健性 ----
    station_names = [f"E_sun_{kind}_{s}" for s in checks.MUON_STATIONS for kind in ("drop", "only")]
    out["by_station"] = checks.subset_auc(scored, station_names, None, n_boot=N_BOOT)
    out["by_station_icme"] = checks.subset_auc(scored, station_names, icme, n_boot=N_BOOT)      # 验证性检验（test_sunward_contrast_in_nagoya_holdout）的功效估计与对照用
    variant_names = ["E_sun", "E_sun_cone30", "E_sun_cone60", "E_sun_band75to105", "E_sun_unit", "E_sun_unit_drop_SaoMartinho",
                     "E_sun_unit_only_SaoMartinho"]
    out["cone_variants"] = {"all": checks.subset_auc(scored, variant_names, None, n_boot=N_BOOT),
                            "icme": checks.subset_auc(scored, variant_names, icme, n_boot=N_BOOT)}
    print("   锥角变体（全部 / ICME）： " + "；".join(
        f"{name} {out['cone_variants']['all'][name]['near_0to6h']['value']:.3f} / {out['cone_variants']['icme'][name]['near_0to6h']['value']:.3f}"
        for name in variant_names), flush=True)
    print("== 第 5 步：逐站（以太阳方向为轴的锥）")
    for name in station_names:
        print(f"   {name:26s} {near_entry(out['by_station'], name)}", flush=True)
    # 回归掉太阳风速度与场强（系数只用参照时刻估计）
    design_neg = np.column_stack([np.ones(len(scored)), scored["neg_V_wind"], scored["neg_B_field"]]).astype(float)
    design_pos = np.column_stack([np.ones(len(scored)), scored["pos_V_wind"], scored["pos_B_field"]]).astype(float)
    target = scored["neg_xi_x"].to_numpy(float)
    ok = np.isfinite(design_neg).all(axis=1) & np.isfinite(target)
    coefficients = np.linalg.lstsq(design_neg[ok], target[ok], rcond=None)[0]
    adjusted = scored[["event_id", "tau", "k", "t_pos", "t_neg"]].copy()
    adjusted["pos_xi_x_adjusted"] = scored["pos_xi_x"].to_numpy(float) - design_pos @ coefficients      # @：矩阵乘向量
    adjusted["neg_xi_x_adjusted"] = scored["neg_xi_x"].to_numpy(float) - design_neg @ coefficients
    out["adjusted_for_wind"] = checks.subset_auc(adjusted, ["xi_x_adjusted"], None, n_boot=N_BOOT)["xi_x_adjusted"]
    out["adjusted_for_wind"]["coefficients"] = {"intercept": float(coefficients[0]), "per_km_s": float(coefficients[1]), "per_nT": float(coefficients[2])}
    out["wind_itself"] = checks.subset_auc(scored, ["V_wind", "B_field"], None, n_boot=N_BOOT)
    print(f"   回归掉 V、B 之后的 xi_x   近 {out['adjusted_for_wind']['near_0to6h']['value']:.3f} {out['adjusted_for_wind']['near_0to6h']['ci95']}"
          f"；V 本身 近 {out['wind_itself']['V_wind']['near_0to6h']['value']:.3f}，B 本身 近 {out['wind_itself']['B_field']['near_0to6h']['value']:.3f}", flush=True)
    # 宁静小时（Dst > -30 nT，2006 年起）里 xi_x 对"太阳风速度相对其 27 天尾随平均的偏离"的回归斜率，
    # 与对流（康普顿-盖廷）各向异性的理论斜率 (2 + gamma) / c 比较，gamma = 2.7
    speed_anomaly = (hourly["V"] - hourly["V"].rolling(27 * 24, min_periods=14 * 24).mean()).to_numpy(float)
    usable = (hourly["Dst"].to_numpy() > -30) & np.isfinite(series["xi_x"]) & np.isfinite(speed_anomaly) & np.asarray(hourly.index >= event_module.GMDN_START)
    observed_slope = float(np.polyfit(speed_anomaly[usable], series["xi_x"][usable], 1)[0])     # [% / (km/s)]
    convective_slope = 100.0 * (2.0 + 2.7) / 299792.458
    out["wind_slope"] = {"observed_pct_per_kms": observed_slope, "convective_pct_per_kms": convective_slope,
                         "ratio": round(convective_slope / observed_slope, 1), "n_hours": int(usable.sum())}
    print(f"   xi_x 对 V 异常的斜率 {observed_slope:.2e} %/(km/s)，对流理论值 {convective_slope:.2e}，相差 {out['wind_slope']['ratio']} 倍", flush=True)
    # 事件级分布（守卫 0）
    at_zero = scored[scored["tau"] == 0]
    out["distribution_tau0"] = {}
    for label, keep in (("all", set(events["event_id"])), ("icme", icme)):
        part = at_zero[at_zero["event_id"].isin(keep)]
        positive = part[part["k"] == 0]["pos_xi_x"].to_numpy(float)
        negative = part["neg_xi_x"].to_numpy(float)
        positive, negative = positive[np.isfinite(positive)], negative[np.isfinite(negative)]
        pooled_std = float(np.sqrt(0.5 * (positive.var() + negative.var())))
        out["distribution_tau0"][label] = {"mean_pos": round(float(positive.mean()), 4), "mean_neg": round(float(negative.mean()), 4),
                                           "std_neg": round(float(negative.std()), 4), "n_pos": len(positive),
                                           "standardized_difference": round(float((positive.mean() - negative.mean()) / pooled_std), 3)}
        d = out["distribution_tau0"][label]
        print(f"   {label}：到达前 6 h 的 xi_x 平均 {d['mean_pos']:+.4f}%，参照 {d['mean_neg']:+.4f}%（标准差 {d['std_neg']:.4f}%），标准化差 {d['standardized_difference']:+.3f}")

    # ---- 第 5 步（续）：剂量关系。到达前最后 6 h 的 E_sun 与随后的激波强度（斯皮尔曼秩相关，27 天块自助法）----
    properties = checks.event_properties(arrays, shocks_era, all_times)
    at_arrival = scored[(scored["tau"] == 0) & (scored["k"] == 0)][["event_id", "t_pos", "pos_E_sun"]]
    merged = at_arrival.merge(properties, left_on="t_pos", right_on="t_arr", how="left")
    out["dose_response"] = {}
    print("== 到达前 6 h 的 E_sun 与随后的激波强度")
    for label, mask in (("all", np.ones(len(merged), bool)), ("icme", merged["event_id"].isin(icme).to_numpy())):
        part = merged[mask]
        blocks = checks.calendar_block_id(part["t_pos"])
        out["dose_response"][label] = {}
        for strength in ("speed_jump", "vb_max", "fd_depth", "min_dst"):
            entry = checks.spearman_with_interval(part["pos_E_sun"].to_numpy(float), part[strength].to_numpy(float), blocks)
            out["dose_response"][label][strength] = entry
            print(f"   {label:5s} {strength:10s} rho = {entry['rho']:+.3f} {entry['ci95']} (n = {entry['n']})", flush=True)

    # ---- 第 6 步：叠加历元 ----
    profile_names = ["E_sun", "E_antisun", "xi_x", "xi_y", "xi_z", "amp", "E_field", "nm_c12", "nm_c18", "nm_A1"]
    tau0 = pairs[pairs["tau"] == 0]
    profiles, binned = [], []
    for label, keep in (("all", set(events["event_id"])), ("icme", icme), ("not_icme", not_icme)):
        part = tau0[tau0["event_id"].isin(keep)]
        table = epoch_profile(series, part, profile_names)
        table["sample"] = label
        profiles.append(table)
        table = epoch_profile_binned(series, part, profile_names)
        table["sample"] = label
        binned.append(table)
    pd.concat(profiles).to_csv(os.path.join(RESULTS_DIR, "sunward_muon_contrast_epoch_hourly.csv"), index=False)
    binned = pd.concat(binned)
    binned.to_csv(os.path.join(RESULTS_DIR, "sunward_muon_contrast_epoch_6h_bins.csv"), index=False)
    # 把论文正文要引用的几个数写进 JSON：ICME 激波到达前最后 6 h 与 12-6 h 的盈余 [%]
    out["epoch_icme"] = {}
    for name in ("E_sun", "E_antisun", "nm_c12"):
        rows = binned[(binned["sample"] == "icme") & (binned["quantity"] == name)].set_index("bin_start")
        out["epoch_icme"][name] = {str(b): {"difference": round(float(rows.loc[b, "difference"]), 4),
                                            "standard_error": round(float(rows.loc[b, "standard_error"]), 4)} for b in rows.index}
    with open(os.path.join(RESULTS_DIR, "sunward_muon_contrast_results.json"), "w") as f:
        json.dump(out, f, indent=1, default=str)
    print("已写出 sunward_muon_contrast_results.json 与 sunward_muon_contrast_epoch_hourly.csv")


if __name__ == "__main__":
    main()
