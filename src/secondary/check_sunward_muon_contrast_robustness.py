"""
check_sunward_muon_contrast_robustness.py —— 朝日盈余 E_sun 的样本、配对、状态与分解
======================================================================

这个文件做什么
--------------
analyze_sunward_muon_contrast 给出了 E_sun 的主要结果。这里以五日隔离事件和六小时窗口检验配对、状态量与通道分解。

  第 1 步  序列：E_sun、沿实测磁场的锥 E_field、E_sun 的"锥内项"与"参照带项"（E_sun = 锥内项 - 参照带项）、台站公共项、
           太阳风速度 V 及其相对 27 天尾随平均的偏离、|B|、F10.7
  第 2 步  有效样本数：每个守卫上真正有 E_sun 值的到达事件与参照时刻各有多少（配对表按中子监测器的条件固定，缪子的缺测另算）
  第 3 步  固定有效样本：只保留"所有守卫上都有 E_sun 值"的事件和参照，重算各守卫的 AUC
  第 4 步  参照不跨时段：参照时刻与它所配的事件不在 2017-01-01 同一侧的配对有多少；去掉它们之后两个时段的 AUC
  第 5 步  配对组内一致率：每个事件只与它自己的参照比（不把所有事件、所有参照混在一起）
  第 6 步  自助法的块长：27、54、81 天
  第 7 步  参照池的情况：不同的参照时刻（及小时）有多少、多少在 90 天以内、不同事件的参照窗口有多少对重叠；只用互不重叠的参照重算
  第 8 步  状态是否可比：V、V 的偏离、|B|、F10.7 本身的 AUC；从 E_sun 里回归掉它们；按 V 三等分后各组的 AUC
  第 9 步  两种轴的比较：E_sun 减 E_field，在两者都有值的窗口上，配对区间
  第 10 步 分解：锥内项、参照带项、台站公共项各自的叠加历元（ICME 激波）

提供的函数
----------
cone_band_parts(...)                 锥内项与参照带项
near_band_bootstrap(part, names, block_days)   近段（守卫 0、3、6 h）平均 AUC 的点估计与自助分布
effective_counts(part, name)         各守卫的有效样本数
keep_complete(scored, name)          只保留所有守卫都有值的事件与参照
keep_same_period(scored, name)       去掉跨时段的参照
matched_concordance(part, name)      配对组内一致率
main()

在工作包根目录运行
------------------
    python src/secondary/reproduce_directional_event_analyses.py --data data --raw-gmdn /本地/GMDN年表 --output 重算结果 --analysis controls

产物
----
输出目录/sunward_muon_contrast_robustness_results.json
输出目录/epoch_parts.csv
"""
import os
import sys
import json
import numpy as np
import pandas as pd

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)
from analysis_core import (PROC_DIR, RESULTS_DIR, EPOCH, load_hourly, load_disturbances, prepare_arrays, build_pairs, pairs_to_matrices,
                     calendar_block_id, bootstrap_auc, bootstrap_statistic)
import fit_muon_anisotropy_and_field_aligned_contrasts as index_module
import test_field_aligned_loss_cone_hypothesis as event_module
import check_field_aligned_contrast_robustness as checks
import analyze_sunward_muon_contrast as vector_module

ROOT_DIR = os.path.dirname(SRC_DIR)
SPLIT = vector_module.SPLIT
GUARDS = event_module.SHORT_GUARDS
NEAR_GUARDS = (0, 3, 6)
N_BOOT = 2000


def interval(values):
    """自助分布 -> [2.5 百分位, 97.5 百分位]。"""
    return [round(float(np.nanpercentile(values, 2.5)), 4), round(float(np.nanpercentile(values, 97.5)), 4)]


# ======================================================================
# 第 1 步
# ======================================================================
def cone_band_parts(residual, weights, stations_of, alpha, cone=checks.BASE_CONE, band=checks.BASE_BAND):
    """E_sun 的两个组成部分：锥内项与参照带项（与 checks.cone_excess 相同的站内平均和站间权重，只是不相减）。

    输入同 checks.cone_excess。输出 (cone_part, band_part)，形状都是 (T,) [%]；cone_part - band_part 就是 E_sun。
    注意：残差已经减去了台站公共项（各通道的中位数），所以两项都是"相对本站公共水平"的量。
    """
    inside = (alpha >= cone[0]) & (alpha <= cone[1])
    reference = (alpha >= band[0]) & (alpha <= band[1])
    n_hours = residual.shape[0]
    sum_cone, sum_band, total = np.zeros(n_hours), np.zeros(n_hours), np.zeros(n_hours)
    for station in checks.MUON_STATIONS:
        cols = np.where(stations_of == station)[0]
        mean_in, w_in = index_module.weighted_group_mean(residual[:, cols], weights[:, cols], inside[:, cols])
        mean_ref, w_ref = index_module.weighted_group_mean(residual[:, cols], weights[:, cols], reference[:, cols])
        usable = (w_in > 0) & (w_ref > 0)
        inverse_variance = np.where(usable, 1.0 / (1.0 / np.where(w_in > 0, w_in, 1.0) + 1.0 / np.where(w_ref > 0, w_ref, 1.0)), 0.0)
        sum_cone += inverse_variance * np.where(usable, mean_in, 0.0)
        sum_band += inverse_variance * np.where(usable, mean_ref, 0.0)
        total += inverse_variance
    safe = np.where(total > 0, total, 1.0)
    return np.where(total > 0, sum_cone / safe, np.nan), np.where(total > 0, sum_band / safe, np.nan)


def build_series(hourly):
    """第 1 步：本文件用到的全部逐小时序列。输出 dict 名 -> 形状 (T,) 的数组。"""
    index = hourly.index
    stored = pd.read_parquet(os.path.join(PROC_DIR, "muon_anisotropy_and_field_aligned_contrasts_hourly.parquet")).set_index("time")
    stored.index = pd.DatetimeIndex(stored.index)
    residual, weights, stations_of, view_gse = checks.load_muon_inputs(index)
    angle_to_sun = checks.pitch_angle(view_gse, vector_module.SUN_DIRECTION)
    cone_part, band_part = cone_band_parts(residual, weights, stations_of, angle_to_sun)
    e_sun = checks.cone_excess(residual, weights, stations_of, angle_to_sun)
    difference = np.nanmax(np.abs(cone_part - band_part - e_sun))
    assert difference < 1e-9, f"锥内项减参照带项应当等于 E_sun（最大差 {difference:.2e}）"
    common = pd.read_parquet(os.path.join(ROOT_DIR, "data", "proc", "gmdn_station_common.parquet")).set_index("time")
    common.index = pd.DatetimeIndex(common.index)
    speed = hourly["V"]
    return {"E_sun": e_sun, "E_field": -stored["D_mu"].reindex(index).to_numpy(float), "cone_part": cone_part, "band_part": band_part,
            "common": common.reindex(index).mean(axis=1).to_numpy(float),       # 四个站公共项的平均（有几个站算几个）
            "V": speed.to_numpy(float), "V_anomaly": (speed - speed.rolling(27 * 24, min_periods=14 * 24).mean()).to_numpy(float),
            "B": hourly["B"].to_numpy(float), "F107": hourly["F107"].to_numpy(float)}


# ======================================================================
# 统计工具
# ======================================================================
def near_band_bootstrap(part, names, block_days=27, n_boot=N_BOOT):
    """近段（守卫 0、3、6 h）平均 AUC：点估计与自助分布（所有量同一批重抽样，可以相减）。

    输入  part : 打过分的配对表的一部分；names : 量名列表；block_days : 自助法的块长 [天]
    输出  (point, boot)：dict 量名 -> 数；dict 量名 -> 形状 (n_boot,) 的数组
    """
    groups = {}
    for tau in NEAR_GUARDS:
        rows = part[part["tau"] == tau]
        channels, times = {}, None
        for name in names:
            positive, negative, times = pairs_to_matrices(rows, name)
            channels[name] = (positive, negative)
        days = ((pd.DatetimeIndex(times) - EPOCH) / pd.Timedelta(days=1)).to_numpy()
        groups[tau] = {"block": np.floor(days / block_days).astype(int), "channels": channels}
    point, boot = bootstrap_auc(groups, n_boot=n_boot, seed=0)
    return ({name: float(np.mean([point[(tau, name)] for tau in NEAR_GUARDS])) for name in names},
            {name: np.mean([boot[(tau, name)] for tau in NEAR_GUARDS], axis=0) for name in names})


def near_entry(part, name, block_days=27, n_boot=N_BOOT):
    """一个量的近段平均 AUC 与区间：{"value", "ci95", "n_events"}。"""
    point, boot = near_band_bootstrap(part, [name], block_days, n_boot)
    return {"value": round(point[name], 4), "ci95": interval(boot[name]), "n_events": int(part["event_id"].nunique())}


def effective_counts(part, name):
    """各守卫上真正有值的到达事件数与参照时刻数。输出 dict 守卫 -> {"n_pos", "n_neg"}。"""
    out = {}
    for tau in GUARDS:
        rows = part[part["tau"] == tau]
        out[str(tau)] = {"n_pos": int(np.isfinite(rows[rows["k"] == 0]["pos_" + name]).sum()), "n_neg": int(np.isfinite(rows["neg_" + name]).sum())}
    return out


def keep_complete(scored, name):
    """只保留"所有守卫上都有值"的事件与参照（其余的置为缺测，表的行数不变）。

    例：某事件在守卫 12 h 的窗口缺测 -> 它在所有守卫上都不参加；它的参照也都不参加
    """
    out = scored.copy()
    event_ok = out[out["k"] == 0].groupby("event_id")["pos_" + name].apply(lambda v: bool(np.isfinite(v).all()))
    reference_ok = out.groupby(["event_id", "k"])["neg_" + name].apply(lambda v: bool(np.isfinite(v).all()))
    event_flag = out["event_id"].map(event_ok).to_numpy(bool)
    reference_flag = np.array([reference_ok[(e, k)] for e, k in zip(out["event_id"], out["k"])])
    out.loc[~event_flag, ["pos_" + name, "neg_" + name]] = np.nan
    out.loc[~reference_flag, "neg_" + name] = np.nan
    return out


def keep_same_period(scored, name):
    """去掉与事件不在 2017-01-01 同一侧的参照。返回 (表, 跨时段的配对数, 总配对数)。"""
    out = scored.copy()
    crossing = ((out["t_pos"] < SPLIT) != (out["t_neg"] < SPLIT)).to_numpy()
    at_zero = (out["tau"] == 0).to_numpy()
    out.loc[crossing, "neg_" + name] = np.nan
    return out, int((crossing & at_zero).sum()), int(at_zero.sum())


def matched_concordance(part, name, n_boot=N_BOOT):
    """配对组内一致率：每个事件只与它自己的参照比，"事件的值更大"的比例（相等算一半），先在近段三个守卫上平均、再在事件之间平均。

    与 AUC 的区别：AUC 把所有事件和所有参照混在一起比；这里每个事件只和时间上邻近、世界时相同的那几个参照比。
    """
    per_guard, times = [], None
    for tau in NEAR_GUARDS:
        positive, negative, times = pairs_to_matrices(part[part["tau"] == tau], name)
        wins = np.where(np.isfinite(negative), (positive[:, None] > negative) + 0.5 * (positive[:, None] == negative), np.nan)
        rate = np.full(len(positive), np.nan)
        has = np.isfinite(positive) & np.isfinite(wins).any(axis=1)
        rate[has] = np.nanmean(wins[has], axis=1)
        per_guard.append(rate)
    stacked = np.stack(per_guard)                                 # (3, 事件数)
    event_rate = np.full(stacked.shape[1], np.nan)
    has = np.isfinite(stacked).any(axis=0)
    event_rate[has] = np.nanmean(stacked[:, has], axis=0)
    blocks = calendar_block_id(times)
    boot = bootstrap_statistic(lambda rows: float(np.nanmean(event_rate[rows])), blocks, n_boot=n_boot)
    return {"value": round(float(np.nanmean(event_rate)), 4), "ci95": interval(boot), "n_events": int(np.isfinite(event_rate).sum())}


def main():
    hourly = load_hourly()
    arrays = prepare_arrays(hourly)
    shocks, _, all_times = load_disturbances()
    in_era = (shocks["time"] >= event_module.GMDN_START) & (shocks["time"] < event_module.GMDN_END)
    shocks_era = shocks[in_era].reset_index(drop=True)
    icme_times = set(shocks_era.loc[shocks_era["is_icme"], "time"])

    # ---- 第 1 步 ----
    series = build_series(hourly)
    pairs, _ = build_pairs(arrays, list(shocks_era["time"]), all_times, guards=GUARDS, isolation_days=5)
    scored = checks.score_pairs(pairs, series)
    events = scored[(scored["tau"] == 0) & (scored["k"] == 0)][["event_id", "t_pos"]].copy()
    events["is_icme"] = [t in icme_times for t in events["t_pos"]]
    every = set(events["event_id"])
    icme = set(events.loc[events["is_icme"], "event_id"])
    discovery = set(events.loc[events["t_pos"] < SPLIT, "event_id"])
    validation = every - discovery
    subsets = {"all": every, "icme": icme, "discovery": discovery, "validation": validation,
               "discovery_icme": discovery & icme, "validation_icme": validation & icme}
    take = lambda table, keep: table[table["event_id"].isin(keep)]
    out = {"config": {"guards": list(GUARDS), "near_guards": list(NEAR_GUARDS), "n_boot": N_BOOT}}

    # ---- 第 2 步：有效样本数 ----
    out["effective_counts"] = {label: effective_counts(take(scored, keep), "E_sun") for label, keep in subsets.items()}
    print("== 第 2 步：E_sun 的有效到达事件数（各守卫）")
    for label in subsets:
        print(f"   {label:16s} " + "  ".join(f"{g}:{v['n_pos']}" for g, v in out["effective_counts"][label].items()), flush=True)

    # ---- 第 3 步：固定有效样本 ----
    complete = keep_complete(scored, "E_sun")
    out["complete_case"] = {}
    print("== 第 3 步：只用所有守卫都有值的事件与参照")
    for label in ("all", "icme", "discovery_icme", "validation_icme", "validation"):
        summary = checks.subset_auc(take(complete, subsets[label]), ["E_sun"], None, n_boot=N_BOOT)["E_sun"]
        summary["n_complete_events"] = effective_counts(take(complete, subsets[label]), "E_sun")["0"]["n_pos"]
        out["complete_case"][label] = summary
        print(f"   {label:16s} n = {summary['n_complete_events']:3d}  近 {summary['near_0to6h']['value']:.3f} {summary['near_0to6h']['ci95']}  逐守卫 " +
              " ".join(f"{g}:{v['value']:.3f}" for g, v in summary["by_guard"].items()), flush=True)

    # ---- 第 4 步：参照不跨时段 ----
    same_period, n_crossing, n_pairs = keep_same_period(scored, "E_sun")
    out["same_period_references"] = {"n_crossing_pairs": n_crossing, "n_pairs": n_pairs}
    print(f"== 第 4 步：跨 2017-01-01 的配对 {n_crossing} / {n_pairs}")
    for label in ("discovery", "validation", "discovery_icme", "validation_icme"):
        out["same_period_references"][label] = near_entry(take(same_period, subsets[label]), "E_sun")
        e = out["same_period_references"][label]
        print(f"   {label:16s} 近 {e['value']:.3f} {e['ci95']}", flush=True)

    # ---- 第 5 步：配对组内一致率 ----
    out["matched_concordance"] = {label: matched_concordance(take(scored, subsets[label]), "E_sun") for label in subsets}
    print("== 第 5 步：配对组内一致率")
    for label, e in out["matched_concordance"].items():
        print(f"   {label:16s} {e['value']:.3f} {e['ci95']} (n = {e['n_events']})", flush=True)

    # ---- 第 6 步：块长 ----
    out["block_length"] = {}
    print("== 第 6 步：自助法块长")
    for label in ("all", "icme"):
        out["block_length"][label] = {str(days): near_entry(take(scored, subsets[label]), "E_sun", block_days=days) for days in (27, 54, 81)}
        print(f"   {label:5s} " + "  ".join(f"{d} 天 {e['value']:.3f} {e['ci95']}" for d, e in out["block_length"][label].items()), flush=True)

    # ---- 第 7 步：参照池 ----
    at_zero = pairs[pairs["tau"] == 0]
    use_count = at_zero.groupby("t_neg")["event_id"].nunique()
    out["reference_pool"] = {"n_pairs": int(len(at_zero)), "n_unique_references": int(len(use_count)),
                             "n_shared_references": int((use_count > 1).sum()),
                             "fraction_within_90_days": round(float((at_zero["match_days"] <= 90).mean()), 3),
                             "median_match_days": round(float(at_zero["match_days"].median()), 1)}
    # 评分用的是整小时的窗口，所以再按"参照时刻所在的小时"统计：有多少个不同的小时；
    # 不同事件的参照窗口（守卫 0，6 小时）之间有多少对在时间上重叠（两个参照小时相差不到 6 小时）
    reference_hour = np.floor(((pd.DatetimeIndex(at_zero["t_neg"]) - EPOCH) / pd.Timedelta(hours=1)).to_numpy()).astype(int)
    order = np.argsort(reference_hour)
    sorted_hour, sorted_event = reference_hour[order], at_zero["event_id"].to_numpy()[order]
    n_overlapping = 0
    for i in range(len(sorted_hour)):                              # 排序后只需往后看到相差 6 小时为止
        j = i + 1
        while j < len(sorted_hour) and sorted_hour[j] - sorted_hour[i] < 6:
            n_overlapping += int(sorted_event[j] != sorted_event[i])
            j += 1
    out["reference_pool"]["n_unique_reference_hours"] = int(len(np.unique(reference_hour)))
    out["reference_pool"]["n_overlapping_window_pairs"] = n_overlapping
    print("== 第 7 步：参照池", out["reference_pool"], flush=True)
    # 敏感性：把参照按时间排开，只留"与上一个保留的参照相差至少 6 小时"的那些（互不重叠），其余参照在所有守卫上都不用
    kept_hours, last_kept = set(), -10 ** 9
    for hour in np.sort(np.unique(reference_hour)):
        if hour - last_kept >= 6:
            kept_hours.add(int(hour))
            last_kept = hour
    scored_hour = np.floor(((pd.DatetimeIndex(scored["t_neg"]) - EPOCH) / pd.Timedelta(hours=1)).to_numpy()).astype(int)
    first_use = ~pd.Series(list(zip(scored["tau"], scored_hour))).duplicated().to_numpy()      # 同一个小时被两个事件用到时只留第一次
    keep_row = np.array([h in kept_hours for h in scored_hour]) & first_use
    thinned = scored.copy()
    thinned.loc[~keep_row, "neg_E_sun"] = np.nan
    out["reference_pool"]["n_nonoverlapping_references"] = int(keep_row[(scored["tau"] == 0).to_numpy()].sum())
    out["nonoverlapping_references"] = {label: near_entry(take(thinned, subsets[label]), "E_sun") for label in ("all", "icme")}
    print(f"   只用互不重叠的参照（{out['reference_pool']['n_nonoverlapping_references']} 个）：全部 "
          f"{out['nonoverlapping_references']['all']['value']:.3f} {out['nonoverlapping_references']['all']['ci95']}；"
          f"ICME {out['nonoverlapping_references']['icme']['value']:.3f} {out['nonoverlapping_references']['icme']['ci95']}", flush=True)

    # ---- 第 8 步：状态 ----
    state_names = ["V", "V_anomaly", "B", "F107"]
    out["state_balance"] = {label: {name: near_entry(take(scored, subsets[label]), name) for name in state_names} for label in ("all", "icme")}
    print("== 第 8 步：状态量本身的 AUC（0.5 = 到达前与参照可比）")
    for label in ("all", "icme"):
        print(f"   {label:5s} " + "  ".join(f"{n} {out['state_balance'][label][n]['value']:.3f}" for n in state_names), flush=True)
    # 回归掉状态量：系数只用参照窗口估计
    design_neg = np.column_stack([np.ones(len(scored))] + [scored["neg_" + n].to_numpy(float) for n in state_names])
    design_pos = np.column_stack([np.ones(len(scored))] + [scored["pos_" + n].to_numpy(float) for n in state_names])
    target = scored["neg_E_sun"].to_numpy(float)
    ok = np.isfinite(design_neg).all(axis=1) & np.isfinite(target)
    coefficients = np.linalg.lstsq(design_neg[ok], target[ok], rcond=None)[0]       # 最小二乘：E_sun = c0 + c1 V + c2 V 偏离 + c3 |B| + c4 F10.7
    adjusted = scored[["event_id", "tau", "k", "t_pos", "t_neg"]].copy()
    adjusted["pos_E_sun_adjusted"] = scored["pos_E_sun"].to_numpy(float) - design_pos @ coefficients     # @：矩阵乘向量
    adjusted["neg_E_sun_adjusted"] = scored["neg_E_sun"].to_numpy(float) - design_neg @ coefficients
    out["state_adjusted"] = {label: near_entry(take(adjusted, subsets[label]), "E_sun_adjusted") for label in ("all", "icme")}
    out["state_adjusted"]["coefficients"] = dict(zip(["intercept"] + state_names, [float(c) for c in coefficients]))
    print(f"   回归掉 V、V 偏离、|B|、F10.7 之后：全部 {out['state_adjusted']['all']['value']:.3f} {out['state_adjusted']['all']['ci95']}；"
          f"ICME {out['state_adjusted']['icme']['value']:.3f} {out['state_adjusted']['icme']['ci95']}", flush=True)
    # 按太阳风速度三等分（分界取自参照窗口），各组内到达前与参照比
    reference_speed = scored["neg_V"].to_numpy(float)
    edges = np.nanquantile(reference_speed, [1 / 3, 2 / 3])
    strata = {"slow": (-np.inf, edges[0]), "medium": (edges[0], edges[1]), "fast": (edges[1], np.inf)}
    stratified = scored[["event_id", "tau", "k", "t_pos", "t_neg"]].copy()
    for label, (low, high) in strata.items():
        in_pos = (scored["pos_V"] > low) & (scored["pos_V"] <= high)
        in_neg = (scored["neg_V"] > low) & (scored["neg_V"] <= high)
        stratified["pos_E_sun_" + label] = scored["pos_E_sun"].where(in_pos)
        stratified["neg_E_sun_" + label] = scored["neg_E_sun"].where(in_neg)
    out["speed_strata"] = {"edges_km_s": [round(float(e), 0) for e in edges]}
    for label in strata:
        entry = near_entry(stratified, "E_sun_" + label)
        entry["n_pos_tau0"] = int(np.isfinite(stratified[(stratified["tau"] == 0) & (stratified["k"] == 0)]["pos_E_sun_" + label]).sum())
        out["speed_strata"][label] = entry
    print(f"   按 V 三等分（分界 {out['speed_strata']['edges_km_s']} km/s）： " +
          "；".join(f"{label} {out['speed_strata'][label]['value']:.3f} {out['speed_strata'][label]['ci95']} (n = {out['speed_strata'][label]['n_pos_tau0']})"
                    for label in strata), flush=True)

    # ---- 第 9 步：两种轴 ----
    common = scored[["event_id", "tau", "k", "t_pos", "t_neg"]].copy()
    both_pos = np.isfinite(scored["pos_E_sun"]) & np.isfinite(scored["pos_E_field"])
    both_neg = np.isfinite(scored["neg_E_sun"]) & np.isfinite(scored["neg_E_field"])
    for name in ("E_sun", "E_field"):
        common["pos_" + name] = scored["pos_" + name].where(both_pos)
        common["neg_" + name] = scored["neg_" + name].where(both_neg)
    out["axis_comparison"] = {}
    print("== 第 9 步：以日地连线为轴 减 以实测磁场为轴（共同有效窗口）")
    for label in ("all", "icme"):
        point, boot = near_band_bootstrap(take(common, subsets[label]), ["E_sun", "E_field"])
        out["axis_comparison"][label] = {"E_sun": round(point["E_sun"], 4), "E_field": round(point["E_field"], 4),
                                         "difference": {"value": round(point["E_sun"] - point["E_field"], 4), "ci95": interval(boot["E_sun"] - boot["E_field"])}}
        e = out["axis_comparison"][label]
        print(f"   {label:5s} {e['E_sun']:.3f} 对 {e['E_field']:.3f}，差 {e['difference']['value']:+.3f} {e['difference']['ci95']}", flush=True)

    # ---- 第 10 步：分解 ----
    tau0 = pairs[(pairs["tau"] == 0) & pairs["event_id"].isin(icme)]
    parts = vector_module.epoch_profile_binned(series, tau0, ["E_sun", "cone_part", "band_part", "common"])
    parts.to_csv(os.path.join(RESULTS_DIR, "epoch_parts.csv"), index=False)
    out["epoch_parts_icme"] = {}
    for name in ("E_sun", "cone_part", "band_part", "common"):
        rows = parts[parts["quantity"] == name].set_index("bin_start")
        out["epoch_parts_icme"][name] = {str(b): {"difference": round(float(rows.loc[b, "difference"]), 4),
                                                  "standard_error": round(float(rows.loc[b, "standard_error"]), 4)} for b in (-48, -24, -12, -6, 0)}
    print("== 第 10 步：ICME 激波，到达事件减参照 [%]（档起点 -12、-6 h）")
    for name, bins in out["epoch_parts_icme"].items():
        print(f"   {name:10s} " + "  ".join(f"{b}: {v['difference']:+.3f} ± {v['standard_error']:.3f}" for b, v in bins.items()), flush=True)

    with open(os.path.join(RESULTS_DIR, "sunward_muon_contrast_robustness_results.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("已写出 sunward_muon_contrast_robustness_results.json 与 epoch_parts.csv")


if __name__ == "__main__":
    main()
