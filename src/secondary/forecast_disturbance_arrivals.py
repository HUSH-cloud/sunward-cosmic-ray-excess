"""
forecast_disturbance_arrivals.py —— 与 forecast_day_ahead_storm_onsets 完全相同的预报协议，只把目标从"新地磁暴开始"换成"行星际激波到达"
======================================================================

这个文件做什么
--------------
forecast_day_ahead_storm_onsets 发现：在完整基线（Dst + L1 + 季节 + 太阳活动 + 27 天重现）之上，宇宙线对"新暴开始"没有可分辨的增量。
现稿里对"激波到达"的连续告警却有增量（evaluate_continuous_event_alarms，但那里的基线只有 4 个量）。为了让两种目标能直接比较，
这里用与 forecast_day_ahead_storm_onsets 相同的特征、相同的模型、相同的前向检验和自助法，只换目标：
    标签：第 [i+L, i+L+24) 小时内是否有已编目的激波到达
    风险集（主要）：之前 24 h 内没有已编目激波到达；宽风险集：所有小时
    基线另加两个到达相关的量：距上次到达的小时数（目录是事后编制的，实时只能近似）、27 天前同一窗口内的到达次数
    次要：只看 ICME 驱动的到达；只看"之后 72 h 内引发 Dst <= -50 nT"的到达（地磁有效到达）
所有函数从 forecast_day_ahead_storm_onsets 导入，这里只有主流程。

在工作包根目录运行
------------------
    python src/secondary/reproduce_secondary_analyses.py --data data --output 重算结果 --analysis short

产物
----
results(_global)/arrival_forecast.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)
from analysis_core import ROOT_DIR, RESULTS_DIR, EPOCH, CALIBRATION_END, load_hourly, load_disturbances
from forecast_day_ahead_storm_onsets import (STORM_DST, FOLLOW_H, WINDOW_H, LEADS, PRIMARY_LEAD, BURN_IN_H, N_BOOT, N_BOOT_SECONDARY,
                                  DST_FEATURES, L1_FEATURES, SEASON_FEATURES, ACTIVITY_FEATURES, EXTENDED_FEATURES,
                                  CR_GROUPS, CR_FEATURES, storm_onsets, feature_table, recurrence_feature,
                                  window_labels, fit_scores, paired_bootstrap)

ARRIVAL_FEATURES = ["hours_since_arrival", "rec27_arrivals"]


def arrival_history(n_hours, arrival_index, lead, window):
    """两个到达相关的基线量。

    输出  (hours_since_arrival, rec27_arrivals)，形状都是 (n_hours,)
          hours_since_arrival[i]：严格早于 i 的最近一次到达距今多少小时（封顶 240）
          rec27_arrivals[i]：27 天前同一目标窗口 [i+lead-648, i+lead+window-648) 内的到达次数
    """
    since = np.full(n_hours, 240.0)
    position = np.searchsorted(arrival_index, np.arange(n_hours), side="left") - 1
    has = position >= 0
    since[has] = np.minimum(np.arange(n_hours)[has] - arrival_index[position[has]], 240.0)
    counts = np.zeros(n_hours)
    np.add.at(counts, arrival_index[(arrival_index >= 0) & (arrival_index < n_hours)], 1.0)   # 每个小时有几次到达
    window_counts = pd.Series(counts).rolling(window, min_periods=1).sum().shift(649 - lead - window).to_numpy()
    return since, window_counts


# ======================================================================
# 主流程
# ======================================================================
def main():
    hourly = load_hourly()
    n = len(hourly)
    dst = hourly["Dst"].to_numpy(float)
    storms = storm_onsets(dst)
    shocks, _, _ = load_disturbances()
    arrival_index = np.unique(np.floor((shocks["time"] - EPOCH) / pd.Timedelta(hours=1)).astype(int).to_numpy())
    is_icme = np.array([bool(shocks.loc[np.floor((shocks["time"] - EPOCH) / pd.Timedelta(hours=1)).astype(int) == h, "is_icme"].any())
                        for h in arrival_index])
    # 地磁有效：到达后 72 h 内 Dst 最小值 <= -50 nT
    geoeffective = np.array([bool(np.nanmin(dst[h:min(h + FOLLOW_H, n)]) <= STORM_DST) if h < n else False for h in arrival_index])
    imf = pd.read_parquet(os.path.join(ROOT_DIR, "data", "proc", "omni_imf_hourly.parquet"))
    imf["time"] = pd.DatetimeIndex(imf["time"])
    features = feature_table(hourly, imf, storms["onset"].to_numpy())
    index = np.arange(n)
    is_test = np.asarray(hourly.index >= CALIBRATION_END)
    first_test = int(np.argmax(is_test))
    days = ((hourly.index - EPOCH) / pd.Timedelta(days=1)).to_numpy()
    block = np.floor(days / 27).astype(int)
    print(f"已编目激波到达 {len(arrival_index)} 次（ICME {int(is_icme.sum())}，地磁有效 {int(geoeffective.sum())}），"
          f"2017 年起 {int((arrival_index >= first_test).sum())} 次", flush=True)
    out = {"config": {"target": "cataloged shock arrival in [t+L, t+L+24 h)", "risk_set": "no cataloged arrival in the preceding 24 h",
                      "arrival_features": ARRIVAL_FEATURES, "leads": list(LEADS), "primary_lead": PRIMARY_LEAD},
           "arrivals": {"n": int(len(arrival_index)), "n_icme": int(is_icme.sum()), "n_geoeffective": int(geoeffective.sum()),
                        "n_test": int((arrival_index >= first_test).sum())},
           "by_lead": {}}
    near = DST_FEATURES + L1_FEATURES
    for lead in LEADS:
        table = features.copy()
        table["rec27"] = recurrence_feature(dst, lead, WINDOW_H)
        table["hours_since_arrival"], table["rec27_arrivals"] = arrival_history(n, arrival_index, lead, WINDOW_H)
        full = DST_FEATURES + L1_FEATURES + SEASON_FEATURES + ACTIVITY_FEATURES + ["rec27"] + ARRIVAL_FEATURES
        columns = full + CR_FEATURES
        finite = np.isfinite(table[columns].to_numpy(float)).all(axis=1) & (index >= BURN_IN_H) & (index + lead + WINDOW_H <= n)
        y_all = window_labels(n, arrival_index, lead)
        entry = {}
        for risk_name, risk in (("strict", (table["hours_since_arrival"] >= 24).to_numpy()), ("loose", np.ones(n, bool))):
            usable = finite & risk
            train = usable & ~is_test & (index + lead + WINDOW_H + FOLLOW_H <= first_test)   # 与 forecast_day_ahead_storm_onsets 相同的训练期边界
            test = usable & is_test
            X = {"near": table[near].to_numpy(float), "near + CR": table[near + CR_FEATURES].to_numpy(float),
                 "full": table[full].to_numpy(float), "full + CR": table[full + CR_FEATURES].to_numpy(float),
                 "CR only": table[CR_FEATURES].to_numpy(float)}
            test_rows = np.where(test)[0]
            position = {row: k for k, row in enumerate(test_rows)}
            test_events = [h for h in arrival_index if h >= first_test]
            event_rows = np.array([position[h - lead] for h in test_events if (h - lead) in position], dtype=int)
            event_windows = [w for w in ([np.array([position[t] for t in range(h - lead - WINDOW_H + 1, h - lead + 1) if t in position])
                                          for h in test_events]) if len(w)]
            labels = y_all[test]
            if risk_name == "strict":
                models = {f"logistic {k}": fit_scores("logistic", X[k], y_all, train, test) for k in X}
                models["boosted full"] = fit_scores("boosted", X["full"], y_all, train, test)
                models["boosted full + CR"] = fit_scores("boosted", X["full + CR"], y_all, train, test)
                pairs = (("logistic full + CR", "logistic full"), ("logistic near + CR", "logistic near"),
                         ("logistic full", "logistic near"), ("boosted full + CR", "boosted full"))
                result = paired_bootstrap(models, labels, block[test], event_rows, event_windows, pairs,
                                          N_BOOT if lead == PRIMARY_LEAD else N_BOOT_SECONDARY)
                result["n_train_hours"] = int(train.sum())
                entry["strict"] = result
                if lead == PRIMARY_LEAD:
                    layer_models = {"logistic full": models["logistic full"], "logistic full + CR": models["logistic full + CR"]}
                    for group, cols in CR_GROUPS.items():
                        layer_models[f"full + {group}"] = fit_scores("logistic", table[full + cols].to_numpy(float), y_all, train, test)
                    entry["layers"] = paired_bootstrap(layer_models, labels, block[test], event_rows, event_windows,
                                                       tuple((f"full + {g}", "logistic full") for g in CR_GROUPS), N_BOOT_SECONDARY)
                # 次要：只看 ICME 到达 / 只看地磁有效到达（另一类到达的窗口不参加评价）
                entry["subsets"] = {}
                for subset, mask in (("icme", is_icme), ("geoeffective", geoeffective)):
                    y_sub = window_labels(n, arrival_index[mask], lead)[test]
                    y_rest = window_labels(n, arrival_index[~mask], lead)[test]
                    keep = ~(y_rest & ~y_sub)
                    remap = {row: k for k, row in enumerate(np.where(keep)[0])}
                    rows = np.array([remap[position[h - lead]] for h in arrival_index[mask]
                                     if h >= first_test and (h - lead) in position and position[h - lead] in remap], dtype=int)
                    sub_models = {k: (models[k][0][keep], models[k][1][keep]) for k in ("logistic full", "logistic full + CR")}
                    entry["subsets"][subset] = paired_bootstrap(sub_models, y_sub[keep], block[test][keep], rows, [],
                                                                (("logistic full + CR", "logistic full"),), N_BOOT_SECONDARY)
            else:
                models = {f"logistic {k}": fit_scores("logistic", X[k], y_all, train, test) for k in ("full", "full + CR")}
                entry["loose"] = paired_bootstrap(models, labels, block[test], event_rows, event_windows,
                                                  (("logistic full + CR", "logistic full"),), N_BOOT_SECONDARY)
        out["by_lead"][str(lead)] = entry
        r = entry["strict"]
        auc, diff = r["auc"], r["auc_diff"]
        fmt = lambda key: f"{diff[key]['value']:+.4f} {diff[key]['ci95']}"
        print(f"L = {lead:3d} h | 测试 {r['n_hours']} 小时，{r['n_events']} 次到达，基率 {r['base_rate']:.3f} | 完整基线 {auc['logistic full']['value']:.3f}"
              f" -> +宇宙线 {auc['logistic full + CR']['value']:.3f}（{fmt('logistic full + CR - logistic full')}）| 近地基线 "
              f"{auc['logistic near']['value']:.3f} -> {auc['logistic near + CR']['value']:.3f}（{fmt('logistic near + CR - logistic near')}）"
              f"| 树 {auc['boosted full']['value']:.3f} -> {auc['boosted full + CR']['value']:.3f}（{fmt('boosted full + CR - boosted full')}）"
              f"| 只用宇宙线 {auc['logistic CR only']['value']:.3f} | 命中(20%,恰好L) {r['hit_strict']['logistic full']['value']:.3f} -> "
              f"{r['hit_strict']['logistic full + CR']['value']:.3f}（{r['hit_strict_diff']['logistic full + CR - logistic full']['value']:+.3f} "
              f"{r['hit_strict_diff']['logistic full + CR - logistic full']['ci95']}）| ICME {entry['subsets']['icme']['auc_diff']['logistic full + CR - logistic full']['value']:+.4f} "
              f"| 地磁有效 {entry['subsets']['geoeffective']['auc_diff']['logistic full + CR - logistic full']['value']:+.4f}"
              f" | 宽风险集 {entry['loose']['auc_diff']['logistic full + CR - logistic full']['value']:+.4f}", flush=True)
    with open(os.path.join(RESULTS_DIR, "arrival_forecast.json"), "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("已写出 arrival_forecast.json")


if __name__ == "__main__":
    main()
