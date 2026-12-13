"""
evaluate_solar_wind_and_activity_references.py —— 公平的基线：不靠宇宙线能知道多少？宇宙线在它之上还多给多少？
======================================================================

这个文件做什么
--------------
探测实验（compare_prearrival_and_reference_windows）里和宇宙线比较的只有一个 L1 量（窗口内 |B| 最大值）。那个基线太弱，有三个漏洞：
  (1) L1 不止 |B| 一个量，而且符号应当由数据决定（孤立激波到达前 |B| 其实偏低）；
  (2) 太阳活动水平：激波多发生在太阳活跃的时段。时间匹配只保证正负样本相隔不超过 90 天，
      而活动区的盛衰以周计，"这几天太阳是不是比平时活跃"在正负样本之间并不对称；
  (3) 近期到达史：扰动成串出现，"几天前刚到过一个"本身就有预报力。
这三样都不需要宇宙线、都能实时知道。这里把它们放进一个基线模型（"known"），
再看加上宇宙线之后区分度提高多少。提高的部分才是宇宙线独有的信息。

特征（每个 24 h 窗口一组；窗口在决策时刻 t_d 之前）
    L1 / 地磁状态（8 个）  |B| 均值与最大值、V 均值与最大值、密度 n 均值、动压均值、Bz 标准差、Dst 最小值
    太阳活动（5 个）       F10.7、F10.7 减之前 27 天 / 81 天平均、黑子数、黑子数减之前 27 天平均
                          （都只用 t_d 前一天及更早的日值）
    近期到达史（1 个）     recency：t_d 之前最近一次已编目扰动到达距今多少小时（封顶 240）
    宇宙线（2 个）         A1（各向异性幅度的窗口最大值）、disp（离散度的窗口最大值）

评价方式
    主结果是"前向检验"：用 2001-2016 的窗口训练逻辑回归，在 2017-2026 的窗口上打分，只在测试期内部算 AUC。
    另报"反向检验"（2017-2026 训练，2001-2016 测试）。两折的分数不合并（不同模型的分数尺度不可比）。
    负样本若与它所配的正样本不在同一个时期（跨界），直接丢掉。
    不需要训练的单个分数（A1、F10.7 异常等）在全部事件上算 AUC。
    AUC 都是短守卫（0、6、12 h）的平均；区间用 27 天块自助法（事件带着自己的负样本一起抽）。
    宇宙线的增量分三种报告：只加 A1、只加 disp、两个都加。

提供的函数
----------
window_l1_features(arrays, t_decision)   一个窗口的 8 个 L1 特征
activity_series(hourly)                  逐小时的太阳活动特征（只用过去的日值）
hours_since_last_disturbance(t, times)   近期到达史
add_features(pairs, arrays, activity, all_times)   配对表 -> 每个窗口一行的长表
fit_and_score(table, columns, train, test)         在 train 上训练、给 test 打分
band_auc(table, scores, rows)            短守卫平均 AUC
evaluate(table, score_dict, differences) 若干分数的 AUC、区间与指定差值的区间
main()

在工作包根目录运行
------------------
    python src/secondary/reproduce_secondary_analyses.py --data data --output 重算结果 --analysis short

产物
----
results(_global)/l1_baseline.json
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)
from analysis_core import (RESULTS_DIR, CALIBRATION_END, MIN_VALID_HOURS, load_hourly, load_disturbances, prepare_arrays,
                     window_index_range, auc_from_scores, calendar_block_id, bootstrap_statistic)

SHORT_GUARDS = (0, 6, 12)
L1_FEATURES = ["B_mean", "B_max", "V_mean", "V_max", "n_mean", "Pdyn_mean", "Bz_std", "dst_min"]
ACTIVITY_FEATURES = ["f107", "f107_minus_27d", "f107_minus_81d", "sunspot", "sunspot_minus_27d"]
KNOWN_FEATURES = L1_FEATURES + ACTIVITY_FEATURES + ["recency"]         # 不靠宇宙线、实时可知的全部特征
CR_FEATURES = ["A1", "disp"]
MODELS = {"L1": L1_FEATURES,
          "L1 + CR": L1_FEATURES + CR_FEATURES,
          "known": KNOWN_FEATURES,
          "known + A1": KNOWN_FEATURES + ["A1"],
          "known + disp": KNOWN_FEATURES + ["disp"],
          "known + CR": KNOWN_FEATURES + CR_FEATURES}
MODEL_DIFFERENCES = (("L1 + CR", "L1"), ("known", "L1"), ("known + A1", "known"), ("known + disp", "known"),
                     ("known + CR", "known"))
SINGLE_SCORES = {"A1": ("A1", +1), "disp": ("disp", +1), "B_max": ("B_max", +1),
                 "F10.7 anomaly (81 d)": ("f107_minus_81d", +1), "F10.7 anomaly (27 d)": ("f107_minus_27d", +1),
                 "recent arrival": ("recency", -1)}          # 第二项是符号：recency 越小（刚到过）越倾向有到达
SINGLE_DIFFERENCES = (("A1", "F10.7 anomaly (81 d)"), ("A1", "recent arrival"), ("A1", "B_max"))
N_BOOT = 1000


def window_l1_features(arrays, t_decision):
    """一个 24 h 窗口的 8 个 L1/地磁状态特征。

    输入  arrays : prepare_arrays 的输出；t_decision : 决策时刻
    输出  dict 特征名 -> 数值；某个量有效小时不足 12 个时该特征为 NaN
    """
    first, last = window_index_range(t_decision)
    sl = slice(first, last + 1)

    def stat(name, function):
        v = arrays[name][sl]
        v = v[np.isfinite(v)]
        return float(function(v)) if len(v) >= MIN_VALID_HOURS else np.nan

    return {"B_mean": stat("B", np.mean), "B_max": stat("B", np.max),
            "V_mean": stat("V", np.mean), "V_max": stat("V", np.max),
            "n_mean": stat("n", np.mean), "Pdyn_mean": stat("Pdyn", np.mean),
            "Bz_std": stat("Bz", np.std), "dst_min": stat("Dst", np.min)}


def activity_series(hourly):
    """逐小时的太阳活动特征，每个时刻只用到"前一天及更早"的日值（实时可得）。

    输入  hourly : load_hourly() 的输出（含 F107、R_sunspot 两列，日值在一天内重复）
    输出  dict 特征名 -> 形状 (n_hours,) 的数组：
        f107                前一天的 F10.7 [sfu]
        f107_minus_27d      前一天的 F10.7 减去再之前 27 天的平均
        f107_minus_81d      同上，81 天
        sunspot             前一天的黑子数
        sunspot_minus_27d   前一天的黑子数减去再之前 27 天的平均
    shift(24)：整体往后挪 24 小时，于是第 i 小时拿到的是 24 小时前的值（"昨天的日值"）。
    rolling(27 * 24).mean()：当前行及之前 27 天的平均；再 shift(48) 后只含"前天及更早"。
    """
    out = {}
    for name, column in (("f107", "F107"), ("sunspot", "R_sunspot")):
        yesterday = hourly[column].shift(24)
        out[name] = yesterday.to_numpy(float)
        for days in ((27, 81) if name == "f107" else (27,)):
            average = hourly[column].rolling(days * 24, min_periods=days * 12).mean().shift(48)
            out[f"{name}_minus_{days}d"] = (yesterday - average).to_numpy(float)
    return out


def hours_since_last_disturbance(t_decision, all_times, cap_hours=240.0):
    """决策时刻之前最近一次已编目扰动（激波或流界面）到达距今多少小时，封顶 cap_hours。

    例：all_times = [1 日 00:00, 3 日 00:00]，t_decision = 3 日 12:00 -> 12.0；t_decision = 20 日 -> 240.0
    """
    i = np.searchsorted(all_times, t_decision.to_datetime64(), side="left") - 1
    if i < 0:
        return cap_hours
    return min(cap_hours, float((t_decision.to_datetime64() - all_times[i]) / np.timedelta64(1, "h")))


def add_features(pairs, arrays, activity, all_times):
    """把配对表变成"每个窗口一行"的长表。

    输入  pairs : build_pairs 的输出（每行 = 事件 x 守卫 x 第 k 个负样本）
    输出  DataFrame，列：event_id, tau, label（1 = 到达前窗口，0 = 无事窗口）,
          t_event（所属事件的到达时刻）, t_ref（这个窗口自己的参考时刻）, A1, disp, 以及全部基线特征
    正样本窗口在 pairs 里对每个 k 重复出现，这里只保留一次（k = 0）。
    """
    def one_window(t_reference, tau):
        t_decision = t_reference - pd.Timedelta(hours=tau)
        features = window_l1_features(arrays, t_decision)
        i = window_index_range(t_decision)[1]                  # 决策时刻之前最后一个完整小时
        features.update({name: float(values[i]) for name, values in activity.items()})
        features["recency"] = hours_since_last_disturbance(t_decision, all_times)
        return features

    rows = []
    for _, r in pairs.iterrows():
        tau = int(r["tau"])
        if r["k"] == 0:
            rows.append({"event_id": r["event_id"], "tau": tau, "label": 1, "t_event": r["t_pos"], "t_ref": r["t_pos"],
                         "A1": r["pos_A1"], "disp": r["pos_disp"], **one_window(r["t_pos"], tau)})
        rows.append({"event_id": r["event_id"], "tau": tau, "label": 0, "t_event": r["t_pos"], "t_ref": r["t_neg"],
                     "A1": r["neg_A1"], "disp": r["neg_disp"], **one_window(r["t_neg"], tau)})
    return pd.DataFrame(rows)


def fit_and_score(table, columns, train, test):
    """在 train 行上训练逻辑回归，给 test 行打分。

    输入  table : 长表；columns : 特征列名；train, test : 形状 (len(table),) 的布尔数组
    输出  形状 (len(table),) 的分数数组，只有 test 行有值（越大越倾向"有激波要来"），其余为 NaN
    标准化用的均值和标准差只来自 train 行。
    """
    X = table[columns].to_numpy(float)
    y = table["label"].to_numpy(int)
    mean, sd = X[train].mean(axis=0), X[train].std(axis=0)
    model = LogisticRegression(max_iter=2000).fit((X[train] - mean) / sd, y[train])
    scores = np.full(len(table), np.nan)
    scores[test] = model.decision_function((X[test] - mean) / sd)
    return scores


def band_auc(table, scores, rows=None):
    """短守卫（0、6、12 h）的平均 AUC。rows：可选的行下标（自助法重采样时用）。"""
    sub = table if rows is None else table.iloc[rows]
    s = scores if rows is None else scores[rows]
    values = []
    for tau in SHORT_GUARDS:
        m = (sub["tau"] == tau).to_numpy()
        y = sub["label"].to_numpy()[m]
        values.append(auc_from_scores(s[m][y == 1], s[m][y == 0]))
    return float(np.mean(values))


def evaluate(table, score_dict, differences, n_boot=N_BOOT):
    """若干分数的短守卫平均 AUC、95% 区间，以及指定的两两之差（同一批重采样）。

    输入  table      : 长表（行下标必须是 0..n-1）
          score_dict : dict 名字 -> 形状 (len(table),) 的分数数组
          differences: [(a, b), ...]，报告 a 的 AUC 减 b 的 AUC
    输出  dict：{"auc": {名字: {"value", "ci95"}}, "differences": {"a - b": {"value", "ci95"}}, "n_events": 事件数}
    重采样单位是事件（27 天日历块）：一个事件的正样本窗口和它的负样本窗口一起进出。
    """
    events = np.sort(table["event_id"].unique())
    event_time = table.drop_duplicates("event_id").set_index("event_id").loc[events, "t_event"]
    blocks = calendar_block_id(event_time)
    event_ids = table["event_id"].to_numpy()
    rows_of = {e: np.where(event_ids == e)[0] for e in events}
    out = {"auc": {}, "differences": {}, "n_events": int(len(events))}
    boots = {}
    for name, s in score_dict.items():
        def statistic(idx, s=s):
            rows = np.concatenate([rows_of[events[i]] for i in idx])
            return band_auc(table, s, rows)
        boots[name] = bootstrap_statistic(statistic, blocks, n_boot=n_boot, seed=0)
        out["auc"][name] = {"value": round(band_auc(table, s), 4),
                            "ci95": [round(float(np.nanpercentile(boots[name], 2.5)), 4),
                                     round(float(np.nanpercentile(boots[name], 97.5)), 4)]}
    for a, b in differences:
        diff = boots[a] - boots[b]
        out["differences"][f"{a} - {b}"] = {"value": round(out["auc"][a]["value"] - out["auc"][b]["value"], 4),
                                            "ci95": [round(float(np.nanpercentile(diff, 2.5)), 4),
                                                     round(float(np.nanpercentile(diff, 97.5)), 4)]}
    return out


def show(title, result):
    """把 evaluate 的结果打印出来。"""
    print(f"  -- {title}（{result['n_events']} 个事件）")
    for name, r in result["auc"].items():
        print(f"     {name:24s} {r['value']:.3f} {r['ci95']}")
    for name, r in result["differences"].items():
        print(f"     差值 {name:34s} {r['value']:+.3f} {r['ci95']}")


def main():
    hourly = load_hourly()
    arrays = prepare_arrays(hourly)
    activity = activity_series(hourly)
    _, _, all_times = load_disturbances()
    out = {"config": {"l1_features": L1_FEATURES, "activity_features": ACTIVITY_FEATURES, "known_features": KNOWN_FEATURES,
                      "cr_features": CR_FEATURES, "short_guards": list(SHORT_GUARDS), "n_boot": N_BOOT,
                      "primary": "forward test: train 2001-2016, test 2017-2026"}}
    for design in ("iso5_shock", "all_shock"):
        pairs = pd.read_csv(os.path.join(RESULTS_DIR, f"pairs_{design}.csv"), parse_dates=["t_pos", "t_neg"])
        pairs = pairs[pairs["tau"].isin(SHORT_GUARDS)]
        table = add_features(pairs, arrays, activity, all_times)
        # ------------------------------------------------------------------
        # 第 1 步：只保留所有特征都有的窗口；丢掉与所配正样本不在同一时期的负样本（跨界）
        # ------------------------------------------------------------------
        n_before = len(table)
        table = table.dropna(subset=KNOWN_FEATURES + CR_FEATURES)
        event_early = (table["t_event"] < CALIBRATION_END).to_numpy()
        window_early = (table["t_ref"] < CALIBRATION_END).to_numpy()
        n_cross = int((event_early != window_early).sum())
        table = table[event_early == window_early].reset_index(drop=True)
        early = (table["t_event"] < CALIBRATION_END).to_numpy()
        print(f"\n== {design}: 窗口 {n_before} -> {len(table)}（其中因跨时期丢掉 {n_cross} 个），"
              f"事件 {table['event_id'].nunique()} 个（2017 年以前 {table.loc[early, 'event_id'].nunique()} 个）", flush=True)
        entry = {"n_windows": int(len(table)), "n_cross_era_windows_dropped": n_cross}

        # ------------------------------------------------------------------
        # 第 2 步：不需要训练的单个分数，全部事件
        # ------------------------------------------------------------------
        single = {name: sign * table[column].to_numpy(float) for name, (column, sign) in SINGLE_SCORES.items()}
        entry["single_scores_all_events"] = evaluate(table, single, SINGLE_DIFFERENCES)
        show("单个分数，全部事件", entry["single_scores_all_events"])

        # ------------------------------------------------------------------
        # 第 3 步：模型。前向（主结果）与反向各算一次，只在各自的测试期内部评价
        # ------------------------------------------------------------------
        for fold_name, train, test in (("forward_train2001_2016_test2017_2026", early, ~early),
                                       ("reverse_train2017_2026_test2001_2016", ~early, early)):
            sub = table[test].reset_index(drop=True)
            scores = {name: fit_and_score(table, columns, train, test)[test] for name, columns in MODELS.items()}
            scores["A1 (no training)"] = table.loc[test, "A1"].to_numpy(float)
            entry[fold_name] = evaluate(sub, scores, MODEL_DIFFERENCES + (("A1 (no training)", "known"),))
            show(fold_name, entry[fold_name])
        out[design] = entry

    with open(os.path.join(RESULTS_DIR, "l1_baseline.json"), "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("\n已写出 l1_baseline.json")


if __name__ == "__main__":
    main()
