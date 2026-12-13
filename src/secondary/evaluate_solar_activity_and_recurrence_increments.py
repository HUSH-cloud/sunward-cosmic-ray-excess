"""
evaluate_solar_activity_and_recurrence_increments.py —— 两个判决性检验：信号的物理来源（沿磁场还是垂直磁场）、业务收益（同样告警负担下多报多少）
======================================================================

这个文件做什么
--------------


甲、物理来源：把各向异性矢量分解到"沿行星际磁场"和"垂直磁场"两个方向
    物理：激波前兆（损失锥）是沿磁力线的现象——朝着太阳方向沿磁力线看过去，粒子变少（激波把它们挡住了），
          或者变多（被激波反射回来）。而日常的日变各向异性（共转）和 B x 梯度漂移主要垂直于磁场。
    做法：逐小时的一阶谐波 (Ac, As) 换成日地坐标系（GSE，x 指向太阳，y 指向黄昏侧）里的"多出来的粒子从哪个方向来"的矢量
              G = (-Ac, -As)
          （台站在地方时 h 看出去的方向是 u = (cos th, sin th)，th = 2 pi (h - 12) / 24；拟合式里 cos(2 pi h/24) = -cos th。）
          名义帕克螺旋角 psi = arctan(Omega r / V)（V = 405 km/s 时为 45 度），朝太阳沿磁力线的单位矢量 s = (cos psi, -sin psi)，
          与它垂直、指向黄昏侧的单位矢量 n = (sin psi, cos psi)。
              P = G . s    朝太阳沿磁力线看过去的强度偏差（负 = 亏损，损失锥的方向；正 = 从太阳方向沿磁力线来的粒子偏多）
              Q = G . n    垂直方向的偏差（正 = 黄昏侧偏多，即共转各向异性增强）
          这里用的是由太阳风速度算出的"名义"磁场方向，不是实测的逐小时磁场方向（项目的 OMNI 表里没有 Bx、By）。
          实测方向起伏很大，所以这是一个偏保守的检验：有信号可信，没有信号不能完全排除。
    每个 24 h 窗口取 6 个分数：沿磁场的亏损 max(-P)、盈余 max(P)、绝对值 max|P|；垂直方向的盈余 max(Q)、亏损 max(-Q)、绝对值 max|Q|。
    三个检验：(1) 主设计（孤立 5 天）短守卫 AUC；(2) 孤立 7 天、守卫到 144 h 的近-远对比（哪个分量在最后 12 h 才出现）；
              (3) 前向检验里加到基线模型上的增量。

乙、业务收益：同样的告警时间占比下，命中率差多少
    evaluate_continuous_event_alarms 里两个逐小时模型（不含宇宙线的基线、加宇宙线）在测试期的告警占比不一样（22.1% 对 19.8%），不能直接比命中率。
    这里在 2017-2026 测试期内把两个模型的阈值都定在"告警恰好占 f 的时间"，再比命中率 H、告警时未来确有到达的比例（PPV），
    给出配对的 27 天块自助法区间，并换算成"每年多提前报出几次到达"。

提供的函数
----------
field_aligned_series(hourly)            逐小时的 P、Q
window_scores(...)                      一个窗口的 6 个方向分数
score_pairs(pairs, series, good)        给配对表每一行算正、负样本窗口的分数
band_auc_with_ci(pairs, name, taus)     若干守卫平均的 AUC 与区间
part_a_direction(...) / part_b_equal_burden(...)   两部分的主流程
main()

在工作包根目录运行
------------------
    python src/secondary/reproduce_secondary_analyses.py --data data --output 重算结果 --analysis short

产物
----
results(_global)/origin_and_benefit.json
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)
from analysis_core import (RESULTS_DIR, EPOCH, CALIBRATION_END, MIN_VALID_HOURS, BLOCK_D, load_hourly, load_disturbances,
                     prepare_arrays, build_pairs, pairs_to_matrices, bootstrap_auc, calendar_block_id,
                     window_index_range, auc_from_scores)
import evaluate_solar_wind_and_activity_references as baseline
from evaluate_continuous_event_alarms import decision_table, event_decision_index, future_arrival_label

OMEGA_R_KM_S = 405.0            # 太阳自转角速度 x 1 au [km/s]：V 等于它时螺旋角为 45 度
SCORES = ("par_deficit", "par_excess", "par_abs", "perp_excess", "perp_deficit", "perp_abs", "A1")
SHORT, DAY, FAR = (0, 6, 12), (24, 36, 48), (96, 120, 144)
LONG_GUARDS = SHORT + DAY + (72,) + FAR
N_BOOT = 1000


# ======================================================================
# 甲：沿磁场 / 垂直磁场
# ======================================================================
def field_aligned_series(hourly, fixed_angle_deg=None):
    """逐小时的沿磁场分量 P 和垂直分量 Q [%]。

    输入  hourly : load_hourly() 的输出（用到 Ac、As、V）
          fixed_angle_deg : 给出时螺旋角固定取这个值（敏感性检验用，这样 P、Q 完全不含太阳风速度的信息）
    输出  (P, Q)，形状都是 (n_hours,)；拟合缺测的小时为 NaN。V 缺测时螺旋角取 45 度。
    例：Ac = -0.5, As = 0（地方时 12 h 方向，即朝太阳看，强度最大）-> G = (0.5, 0)，psi = 45 度时 P = Q = 0.354
    """
    gx, gy = -hourly["Ac"].to_numpy(float), -hourly["As"].to_numpy(float)
    speed = hourly["V"].to_numpy(float)
    psi = np.arctan(OMEGA_R_KM_S / np.where(np.isfinite(speed) & (speed > 200), speed, OMEGA_R_KM_S))
    if fixed_angle_deg is not None:
        psi = np.full(len(speed), np.deg2rad(fixed_angle_deg))
    p = gx * np.cos(psi) - gy * np.sin(psi)          # G . s，s = (cos psi, -sin psi)
    q = gx * np.sin(psi) + gy * np.cos(psi)          # G . n，n = (sin psi, cos psi)
    return p, q


def window_scores(series, good, t_decision):
    """一个 24 h 窗口的 6 个方向分数和总幅度。合格小时不足 12 个时返回 None。

    输入  series : dict，含 "P"、"Q"、"A1" 三个逐小时数组；good : 合格小时的布尔数组；t_decision : 决策时刻
    """
    first, last = window_index_range(t_decision)
    if first < 0 or last >= len(good):
        return None
    ok = good[first:last + 1] & np.isfinite(series["P"][first:last + 1])
    if ok.sum() < MIN_VALID_HOURS:
        return None
    p, q, a1 = (series[k][first:last + 1][ok] for k in ("P", "Q", "A1"))
    return {"par_deficit": float(np.max(-p)), "par_excess": float(np.max(p)), "par_abs": float(np.max(np.abs(p))),
            "perp_excess": float(np.max(q)), "perp_deficit": float(np.max(-q)), "perp_abs": float(np.max(np.abs(q))),
            "A1": float(np.max(a1))}


def score_pairs(pairs, series, good):
    """给配对表的每一行补上正、负样本窗口的 7 个分数（列名 pos_<分数>、neg_<分数>）。"""
    out = pairs[["event_id", "tau", "k", "t_pos", "t_neg"]].copy()
    cache = {}
    def cached(t_reference, tau):
        key = (t_reference, tau)
        if key not in cache:
            cache[key] = window_scores(series, good, t_reference - pd.Timedelta(hours=int(tau))) or {}
        return cache[key]
    for side, column in (("pos", "t_pos"), ("neg", "t_neg")):
        rows = [cached(t, tau) for t, tau in zip(out[column], out["tau"])]
        for name in SCORES:
            out[f"{side}_{name}"] = [r.get(name, np.nan) for r in rows]
    return out


def band_table(scored, bands, n_boot=N_BOOT):
    """各分数在各守卫段的平均 AUC、区间，以及第一个守卫段减最后一个守卫段之差（同一批重采样）。

    输入  scored : score_pairs 的输出；bands : dict 段名 -> 守卫列表
    输出  dict 分数 -> {段名: {"value", "ci95"}, "first_minus_last": {...}}
    """
    groups = {}
    for tau in sorted({t for taus in bands.values() for t in taus}):
        part = scored[scored["tau"] == tau]
        channels, times = {}, None
        for name in SCORES:
            pos, neg, times = pairs_to_matrices(part, name)
            channels[name] = (pos, neg)
        groups[tau] = {"block": calendar_block_id(times), "channels": channels}
    point, boot = bootstrap_auc(groups, n_boot=n_boot, seed=0)
    interval = lambda v: [round(float(np.nanpercentile(v, 2.5)), 4), round(float(np.nanpercentile(v, 97.5)), 4)]
    out = {}
    names = list(bands)
    for name in SCORES:
        entry, band_boot = {}, {}
        for band, taus in bands.items():
            band_boot[band] = np.mean([boot[(t, name)] for t in taus], axis=0)
            entry[band] = {"value": round(float(np.mean([point[(t, name)] for t in taus])), 4), "ci95": interval(band_boot[band])}
        if len(names) > 1:
            entry["first_minus_last"] = {"value": round(entry[names[0]]["value"] - entry[names[-1]]["value"], 4),
                                         "ci95": interval(band_boot[names[0]] - band_boot[names[-1]])}
        out[name] = entry
    return out


def part_a_direction(hourly, arrays, shocks, all_times):
    p, q = field_aligned_series(hourly)
    series = {"P": p, "Q": q, "A1": hourly["A1"].to_numpy(float)}
    good = (hourly["valid"] > 0.5).to_numpy()
    out = {"config": {"spiral": "nominal Parker angle from hourly V; not the measured field direction", "scores": list(SCORES)}}

    # ---- (1) 主设计：孤立 5 天，短守卫 ----
    pairs = pd.read_csv(os.path.join(RESULTS_DIR, "pairs_iso5_shock.csv"), parse_dates=["t_pos", "t_neg"])
    pairs = pairs[pairs["tau"].isin(SHORT)].reset_index(drop=True)
    scored = score_pairs(pairs, series, good)
    out["iso5_short"] = band_table(scored, {"short": SHORT})
    print("== 主设计（孤立 5 天，0-12 h）", flush=True)
    for name in SCORES:
        e = out["iso5_short"][name]["short"]
        print(f"   {name:13s} {e['value']:.3f} {e['ci95']}", flush=True)

    # ---- (2) 孤立 7 天，守卫到 144 h：哪个分量在最后 12 h 才出现 ----
    long_pairs, _ = build_pairs(arrays, shocks["time"], all_times, guards=LONG_GUARDS, isolation_days=7)
    scored_long = score_pairs(long_pairs, series, good)
    out["iso7_guard_profile"] = band_table(scored_long, {"near_0to12h": SHORT, "day_24to48h": DAY, "far_96to144h": FAR})
    out["iso7_n_events"] = int(long_pairs["event_id"].nunique())
    # ---- 敏感性：螺旋角固定为 45 度（不用太阳风速度），主设计与近-远对比各算一遍 ----
    p45, q45 = field_aligned_series(hourly, fixed_angle_deg=45.0)
    series45 = {"P": p45, "Q": q45, "A1": series["A1"]}
    out["fixed45_iso5_short"] = band_table(score_pairs(pairs, series45, good), {"short": SHORT})
    out["fixed45_iso7_guard_profile"] = band_table(score_pairs(long_pairs, series45, good),
                                                   {"near_0to12h": SHORT, "far_96to144h": FAR})
    print(f"== 孤立 7 天（{out['iso7_n_events']} 个事件）：近 / 远 / 近-远", flush=True)
    for name in SCORES:
        e = out["iso7_guard_profile"][name]
        print(f"   {name:13s} 近 {e['near_0to12h']['value']:.3f}  远 {e['far_96to144h']['value']:.3f} {e['far_96to144h']['ci95']}  "
              f"近-远 {e['first_minus_last']['value']:+.3f} {e['first_minus_last']['ci95']}", flush=True)

    # ---- (3) 前向检验：加到基线模型上的增量（孤立 5 天与全部到达） ----
    activity = baseline.activity_series(hourly)
    out["forward_increment"] = {}
    for design in ("iso5_shock", "all_shock"):
        pairs = pd.read_csv(os.path.join(RESULTS_DIR, f"pairs_{design}.csv"), parse_dates=["t_pos", "t_neg"])
        pairs = pairs[pairs["tau"].isin(SHORT)]
        table = baseline.add_features(pairs, arrays, activity, all_times)
        direction = [window_scores(series, good, t - pd.Timedelta(hours=int(tau))) or {} for t, tau in zip(table["t_ref"], table["tau"])]
        for name in SCORES[:-1]:
            table[name] = [d.get(name, np.nan) for d in direction]
        table = table.dropna(subset=baseline.KNOWN_FEATURES + ["A1"] + list(SCORES[:-1]))
        same_era = (table["t_event"] < CALIBRATION_END).to_numpy() == (table["t_ref"] < CALIBRATION_END).to_numpy()
        table = table[same_era].reset_index(drop=True)
        early = (table["t_event"] < CALIBRATION_END).to_numpy()
        sub = table[~early].reset_index(drop=True)
        scores = {"known": baseline.fit_and_score(table, baseline.KNOWN_FEATURES, early, ~early)[~early]}
        for name in SCORES:
            scores[f"known + {name}"] = baseline.fit_and_score(table, baseline.KNOWN_FEATURES + [name], early, ~early)[~early]
        result = baseline.evaluate(sub, scores, tuple((f"known + {name}", "known") for name in SCORES), n_boot=N_BOOT)
        out["forward_increment"][design] = result
        print(f"== 前向检验增量，{design}（{result['n_events']} 个测试事件）", flush=True)
        for name in SCORES:
            e = result["differences"][f"known + {name} - known"]
            print(f"   {name:13s} {e['value']:+.4f} {e['ci95']}", flush=True)
    return out


# ======================================================================
# 乙：同样告警负担下的命中率
# ======================================================================
def part_b_equal_burden(hourly, shocks, all_times):
    table = decision_table(hourly)
    n_hours = len(table)
    decision_times = table.index.tz_convert("UTC").tz_localize(None).to_numpy("datetime64[ns]")
    last = np.searchsorted(all_times, decision_times, side="left") - 1
    hours_since = np.where(last >= 0, (decision_times - all_times[np.clip(last, 0, None)]) / np.timedelta64(1, "h"), 240.0)
    table["recency"] = -np.minimum(hours_since.astype(float), 240.0)
    table["f107_anom"] = hourly["F107"].shift(24) - hourly["F107"].rolling(81 * 24, min_periods=81 * 12).mean().shift(48)
    models = {"known": ["dst_drop", "B", "recency", "f107_anom"],
              "known+CR": ["dst_drop", "B", "recency", "f107_anom", "A1", "disp", "A0_drop"]}
    in_train = np.asarray(table.index < CALIBRATION_END)
    usable = np.isfinite(table[models["known+CR"]].to_numpy(float)).all(axis=1)
    test = usable & ~in_train
    block = np.floor(((table.index - EPOCH) / pd.Timedelta(days=1)).to_numpy() / BLOCK_D).astype(int)
    years = test.sum() / (24 * 365.25)
    out = {"test_years_usable": round(float(years), 2)}
    for lead in (0, 12):
        label = future_arrival_label(n_hours, shocks["time"], lead)
        events = event_decision_index(shocks["time"], lead)
        events = events[(events >= 0) & (events < n_hours)]
        events = events[test[events]]
        score = {}
        for name, features in models.items():
            X = table[features].to_numpy(float)
            mean, sd = X[usable & in_train].mean(axis=0), X[usable & in_train].std(axis=0)
            model = LogisticRegression(max_iter=500).fit((X[usable & in_train] - mean) / sd, label[usable & in_train])
            s = np.full(n_hours, np.nan)
            s[usable] = model.decision_function((X[usable] - mean) / sd)
            score[name] = s
        blocks = np.unique(block[test])
        hours_by_block = {b: np.where(test & (block == b))[0] for b in blocks}
        events_by_block = {b: events[block[events] == b] for b in blocks}
        rng = np.random.default_rng(0)
        draws = [rng.choice(blocks, len(blocks), replace=True) for _ in range(N_BOOT)]
        for fraction in (0.10, 0.20, 0.30):
            # 阈值定在测试期内：两个模型的告警都恰好占 fraction 的时间（同样的告警负担）
            alarm = {name: s >= np.quantile(s[test], 1.0 - fraction) for name, s in score.items()}
            H = {name: float(a[events].mean()) for name, a in alarm.items()}
            ppv = {name: float(label[test & a].mean()) for name, a in alarm.items()}
            # 自助法：每次重抽之后，两个模型的阈值都按"这次抽到的小时"的分数重新定，
            # 这样每次重抽里两个告警都恰好占 fraction 的时间，保持相同告警占比。
            # 阈值是测试期分数的分位数，只为对齐告警负担：这是回溯比较，不是事先就能定下的业务阈值。
            dH, dP = [], []
            for drawn in draws:
                e = np.concatenate([events_by_block[b] for b in drawn])
                h = np.concatenate([hours_by_block[b] for b in drawn])
                if len(e) == 0:
                    continue
                on = {name: (lambda idx, s=s, t=np.quantile(s[h], 1.0 - fraction): s[idx] >= t) for name, s in score.items()}
                dH.append(on["known+CR"](e).mean() - on["known"](e).mean())
                dP.append(label[h[on["known+CR"](h)]].mean() - label[h[on["known"](h)]].mean())
            interval = lambda v: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
            entry = {"n_events": int(len(events)), "hit_known": round(H["known"], 4), "hit_known_plus_CR": round(H["known+CR"], 4),
                     "hit_gain": round(H["known+CR"] - H["known"], 4), "hit_gain_ci95": interval(dH),
                     "ppv_known": round(ppv["known"], 4), "ppv_known_plus_CR": round(ppv["known+CR"], 4),
                     "ppv_gain": round(ppv["known+CR"] - ppv["known"], 4), "ppv_gain_ci95": interval(dP),
                     "base_rate": round(float(label[test].mean()), 4),
                     "extra_arrivals_warned_per_year": round((H["known+CR"] - H["known"]) * len(events) / years, 2),
                     "extra_per_year_ci95": [round(v * len(events) / years, 2) for v in interval(dH)]}
            out[f"lead{lead}|alarm{int(fraction * 100)}pct"] = entry
            print(f"   提前 {lead:2d} h，告警占 {int(fraction * 100)}%：命中 {entry['hit_known']:.3f} -> {entry['hit_known_plus_CR']:.3f} "
                  f"（+{entry['hit_gain']:.3f} {entry['hit_gain_ci95']}），PPV {entry['ppv_known']:.3f} -> {entry['ppv_known_plus_CR']:.3f} "
                  f"（{entry['ppv_gain']:+.3f} {entry['ppv_gain_ci95']}），每年多报 {entry['extra_arrivals_warned_per_year']} 次 "
                  f"{entry['extra_per_year_ci95']}（共 {len(events)} 次到达 / {years:.1f} 年）", flush=True)
    return out


def main():
    hourly = load_hourly()
    arrays = prepare_arrays(hourly)
    shocks, _, all_times = load_disturbances()
    print("######## 乙：同样告警负担下的收益（测试期 2017-2026）", flush=True)
    benefit = part_b_equal_burden(hourly, shocks, all_times)
    print("######## 甲：沿磁场 / 垂直磁场", flush=True)
    direction = part_a_direction(hourly, arrays, shocks, all_times)
    with open(os.path.join(RESULTS_DIR, "origin_and_benefit.json"), "w") as f:
        json.dump({"direction": direction, "equal_burden": benefit}, f, indent=1, ensure_ascii=False)
    print("已写出 origin_and_benefit.json")


if __name__ == "__main__":
    main()
