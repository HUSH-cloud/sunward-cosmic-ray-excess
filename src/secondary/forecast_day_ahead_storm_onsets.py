"""
forecast_day_ahead_storm_onsets.py —— 宇宙线能否改善地磁暴预报：逐小时的"新暴开始"概率预报，比较基线与基线 + 宇宙线
======================================================================

这个文件做什么
--------------
以预先设定的风险集、地磁暴标签、季节项与事件命中定义，在每个合格小时生成概率预报。
    每个整点 t（决策时刻）问："从 t 之后 L 小时起的 24 小时内，会不会有一次新地磁暴开始？"
    只用 t 之前已经结束的小时的数据；只在"之前 24 小时 Dst 都高于 -50 nT"的时刻做预报（主要风险集）。
比较：
    近地基线（RAA 论文式）   Dst 历史 + L1 太阳风
    完整基线                 再加季节项、太阳活动、27 天前同期的 Dst
    以上两者各自 + 宇宙线     形成 2 x 2 的对照
前向检验：2001-2016 训练，2017-2026 测试。主要终点：提前量 L = 24 h（即 24-48 h 之后的暴），逻辑回归，
完整基线 + 宇宙线 与 完整基线 的 AUC 之差。其余都是次要结果。

  第 1 步  由 Dst 定出每次暴的开始时刻、之后 72 h 内的最小 Dst（强暴 = 其中 <= -100 nT）
  第 2 步  逐小时特征表（所有特征只用决策时刻之前的数据）
  第 3 步  每个提前量：风险集、标签、训练、测试期打分
  第 4 步  指标：AUC、Brier 分数之差、PR-AUC、同等告警占比下的事件命中率；27 天块自助法的配对区间
  第 5 步  次要：梯度提升树、强暴、按驱动、宇宙线信息分层消融、较宽风险集、54 / 81 天块长、扩展基线（加 AE、Kp）

提供的函数
----------
storm_onsets(dst)                         暴的开始时刻（小时下标）与之后 72 h 的最小 Dst
past(series, hours, how)                  决策时刻之前若干小时的统计量（只含过去）
spectral_series(network)                  高、低截止刚度台站的密度响应之差（逐小时）
feature_table(hourly, imf, onset_index)   逐小时特征
recurrence_feature(dst, lead, window)     27 天前同一目标窗口内的最小 Dst
window_labels(n, event_index, lead)       每个决策时刻的标签
fit_scores(kind, X, y, train, test)       训练逻辑回归或梯度提升树，给测试期打分
fast_auc / average_precision              AUC 与 PR-AUC
paired_bootstrap(...)                     多个模型在同一批重抽样上的指标与配对差值
main()

在工作包根目录运行
------------------
    python src/secondary/reproduce_secondary_analyses.py --data data --output 重算结果 --analysis day-ahead

产物
----
results(_global)/storm_forecast.json
results(_global)/storm_onsets.csv           暴的列表
results(_global)/primary_predictions.parquet 主要提前量上测试期的预测概率（画可靠性图用）
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)
from analysis_core import ROOT_DIR, PROC_DIR, RESULTS_DIR, EPOCH, CALIBRATION_END, CUTOFF_GV, load_hourly, load_disturbances
from evaluate_solar_activity_and_recurrence_increments import field_aligned_series

STORM_DST = -50.0          # [nT] 暴的门槛
INTENSE_DST = -100.0       # [nT] 强暴门槛（看暴开始后 FOLLOW_H 小时内的最小 Dst）
QUIET_BEFORE_H = 24        # 暴开始之前至少这么多小时 Dst > -50 nT
FOLLOW_H = 72              # [h] 强暴的随访期
WINDOW_H = 24              # 目标窗口长度 W
LEADS = (0, 6, 12, 24, 48, 72, 96)
PRIMARY_LEAD = 24
BURN_IN_H = 100 * 24       # 开头 100 天不用（90 天滚动分位数等需要历史）
N_BOOT = 1000              # 主要终点的自助法次数
N_BOOT_SECONDARY = 1000    # 次要结果的自助法次数（与主要终点相同）
THIN = 1                   # 自助法用全部测试小时
ALARM_FRACTION = 0.20
HIGH_CUTOFF_GV, LOW_CUTOFF_GV = 4.0, 1.0      # 刚度谱特征：高截止刚度台站（>= 4 GV）与极区台站（< 1 GV）

DST_FEATURES = ["dst_last", "dst_min24", "dst_change6", "hours_since_storm"]
L1_FEATURES = ["B_last", "Bz_last", "V_last", "n_last", "Pdyn_last", "B_max24", "V_max24", "Bz_min24", "VBs_mean6"]
SEASON_FEATURES = ["doy_sin", "doy_cos", "doy_sin2", "doy_cos2"]
ACTIVITY_FEATURES = ["f107", "f107_m27", "f107_m81", "ssn", "ssn_m27"]
EXTENDED_FEATURES = ["AE_max24", "Kp_max24"]
# 宇宙线信息分层（按物理含义预先分组）
CR_GROUPS = {"level": ["a1_max24", "a1_mean24", "a1_last", "disp_max24", "a0_last", "a0_min24"],
             "recent_change": ["a1_change", "disp_change", "a0_change24", "a0_dev7d"],
             "slow_state": ["a1_mean7d", "disp_mean7d", "a0_mean7d", "a1_rank90"],
             "spectrum": ["spec_mean24", "spec_dev7d"],
             "direction": ["perp_excess24", "par_deficit24"]}
CR_FEATURES = [f for group in CR_GROUPS.values() for f in group]


# ======================================================================
# 第 1 步：暴的开始
# ======================================================================
def storm_onsets(dst):
    """由逐小时 Dst 定出每次暴的开始时刻。

    输入  dst : 形状 (n_hours,) 的数组 [nT]，下标 h 是第 h 个小时（覆盖 [h, h+1) 小时）
    输出  DataFrame，每行一次暴：onset（开始的小时下标）、min_dst（整次暴的最小 Dst）、
          min72（开始后 72 h 内的最小 Dst）、intense（min72 <= -100）
    规则：Dst 首次 <= -50 nT 的小时为开始，要求之前 24 个小时 Dst 都 > -50 nT（缺测按"不是暴"处理）；
          整次暴一直算到 Dst 回到 > -50 nT 并连续保持 24 h 为止。
    例：之前 24 h 都高于 -50，Dst = [..., -20, -60, -80, -40, ...] -> 第一个 -60 所在的小时是开始
    """
    below = np.nan_to_num(dst, nan=0.0) <= STORM_DST
    onsets, minima, minima72 = [], [], []
    h, n = QUIET_BEFORE_H, len(dst)
    while h < n:
        if below[h] and not below[h - QUIET_BEFORE_H:h].any():
            end, quiet_run = h, 0
            while end + 1 < n and quiet_run < QUIET_BEFORE_H:      # 往后找这次暴的结束
                end += 1
                quiet_run = 0 if below[end] else quiet_run + 1
            onsets.append(h)
            minima.append(float(np.nanmin(dst[h:end + 1])))
            minima72.append(float(np.nanmin(dst[h:min(h + FOLLOW_H, n)])))
            h = end
        h += 1
    table = pd.DataFrame({"onset": onsets, "min_dst": minima, "min72": minima72})
    table["intense"] = table["min72"] <= INTENSE_DST
    return table


# ======================================================================
# 第 2 步：特征
# ======================================================================
def past(series, hours, how, min_fraction=0.5):
    """决策时刻之前 hours 个完整小时的统计量。

    输入  series : pandas Series（逐小时）；hours : 窗口长度；how : "max" / "min" / "mean"
    输出  Series，第 i 个值只用到第 i-hours ... i-1 个小时（rolling 含当前行往前数，再 shift(1) 就不含当前小时）
    """
    rolled = series.rolling(hours, min_periods=max(1, int(hours * min_fraction)))
    return getattr(rolled, how)().shift(1)


def spectral_series(index):
    """逐小时的"刚度谱"量：高截止刚度台站与极区台站的密度响应之差 [%]。

    做法：每个台站的去趋势异常 a'_s 先除以它自己的密度响应 kappa_s（build_neutron_monitor_baseline_network / build_neutron_monitor_analysis_networks 标定的），
          这样纯粹的各向同性下降在所有台站上都变成同一个数；再取高截止刚度台站（>= 4 GV）的平均减去极区台站（< 1 GV）的平均。
          福布什下降的刚度谱变硬或变软、或者高低刚度台站看到不同的各向异性，这个差就会偏离 0。
    输入  index : 逐小时时间轴
    输出  形状 (n_hours,) 的数组；台站不足时为 NaN
    """
    anomalies = pd.read_parquet(os.path.join(PROC_DIR, "neutron_monitor_detrended_anomalies_hourly.parquet")).set_index("time")
    anomalies.index = pd.DatetimeIndex(anomalies.index)
    anomalies = anomalies.reindex(index)
    with open(os.path.join(RESULTS_DIR, "instrument.json")) as f:
        kappa = {s: e["kappa"] for s, e in json.load(f)["kappa"].items()}
    stations = [s for s in anomalies.columns if s in kappa]
    high = [s for s in stations if CUTOFF_GV[s] >= HIGH_CUTOFF_GV]
    low = [s for s in stations if CUTOFF_GV[s] < LOW_CUTOFF_GV]
    scaled = anomalies[stations] / pd.Series(kappa)[stations]
    high_mean = scaled[high].mean(axis=1).where(scaled[high].notna().sum(axis=1) >= 2)
    low_mean = scaled[low].mean(axis=1).where(scaled[low].notna().sum(axis=1) >= 3)
    return (high_mean - low_mean).to_numpy(float), high, low


def feature_table(hourly, imf, onset_index):
    """逐小时的特征表。第 i 行 = 决策时刻 EPOCH + i 小时，只用第 i-1 个小时及以前的数据。

    输入  hourly : load_hourly() 的输出；imf : prepare_omni_hourly_imf 的表（含 AE、Kp）；onset_index : 暴开始的小时下标
    输出  DataFrame，列见 DST/L1/SEASON/ACTIVITY/EXTENDED/CR 各组
    """
    n = len(hourly)
    good = hourly["valid"] > 0.5
    out = pd.DataFrame(index=hourly.index)
    dst = hourly["Dst"]
    # ---- 地磁：Dst 历史 ----
    out["dst_last"] = dst.shift(1)
    out["dst_min24"] = past(dst, 24, "min")
    out["dst_change6"] = dst.shift(1) - dst.shift(7)
    since = np.full(n, 240.0)
    position = np.searchsorted(onset_index, np.arange(n), side="left") - 1     # 严格早于 i 的最近一次暴开始
    has = position >= 0
    since[has] = np.minimum(np.arange(n)[has] - onset_index[position[has]], 240.0)
    out["hours_since_storm"] = since
    # ---- L1：最近一小时（缺测时用 3 小时内最近的值）与 24 h 统计量；Bz 是 GSM 坐标 ----
    for name, column in (("B_last", "B"), ("Bz_last", "Bz"), ("V_last", "V"), ("n_last", "n"), ("Pdyn_last", "Pdyn")):
        out[name] = hourly[column].ffill(limit=3).shift(1)
    out["B_max24"] = past(hourly["B"], 24, "max")
    out["V_max24"] = past(hourly["V"], 24, "max")
    out["Bz_min24"] = past(hourly["Bz"], 24, "min")
    vbs = hourly["V"] * np.clip(-hourly["Bz"], 0, None) / 1000.0              # V*Bs [mV/m]，Bs = max(-Bz_GSM, 0)
    out["VBs_mean6"] = past(vbs, 6, "mean")
    # ---- 季节：年内一阶、二阶谐波（二阶对应春秋分附近暴多的半年变化） ----
    day = hourly.index.dayofyear.to_numpy(float)
    for k, suffix in ((1, ""), (2, "2")):
        out["doy_sin" + suffix] = np.sin(2 * np.pi * k * day / 365.25)
        out["doy_cos" + suffix] = np.cos(2 * np.pi * k * day / 365.25)
    # ---- 太阳活动：昨天的日值及其相对之前 27 / 81 天平均的偏离 ----
    for name, column in (("f107", "F107"), ("ssn", "R_sunspot")):
        yesterday = hourly[column].shift(24)
        out[name] = yesterday
        for days in ((27, 81) if name == "f107" else (27,)):
            out[f"{name}_m{days}"] = yesterday - hourly[column].rolling(days * 24, min_periods=days * 12).mean().shift(48)
    # ---- 扩展基线（敏感性）：AE、Kp 的过去 24 h 最大值 ----
    extra = imf.set_index("time").reindex(hourly.index)
    out["AE_max24"] = past(extra["AE"], 24, "max")
    out["Kp_max24"] = past(extra["Kp"], 24, "max")
    # ---- 宇宙线：只用合格小时 ----
    a1, disp, a0 = (hourly[c].where(good) for c in ("A1", "disp", "A0"))
    out["a1_max24"] = past(a1, 24, "max")
    out["a1_mean24"] = past(a1, 24, "mean")
    out["a1_last"] = a1.ffill(limit=3).shift(1)
    out["disp_max24"] = past(disp, 24, "max")
    out["a0_last"] = a0.ffill(limit=3).shift(1)
    out["a0_min24"] = past(a0, 24, "min")
    out["a1_mean7d"] = past(a1, 168, "mean")
    out["disp_mean7d"] = past(disp, 168, "mean")
    out["a0_mean7d"] = past(a0, 168, "mean")
    out["a1_rank90"] = out["a1_max24"].rolling(90 * 24, min_periods=30 * 24).rank(pct=True)   # 只用当前及之前的值
    out["a1_change"] = past(a1, 6, "mean") - out["a1_mean7d"]          # 最近 6 h 相对过去 7 天的变化
    out["disp_change"] = past(disp, 6, "mean") - out["disp_mean7d"]
    out["a0_change24"] = out["a0_last"] - a0.ffill(limit=3).shift(25)
    out["a0_dev7d"] = out["a0_last"] - out["a0_mean7d"]
    spectrum, _, _ = spectral_series(hourly.index)
    spectrum = pd.Series(spectrum, index=hourly.index).where(good)
    out["spec_mean24"] = past(spectrum, 24, "mean")
    out["spec_dev7d"] = out["spec_mean24"] - past(spectrum, 168, "mean")
    p, q = field_aligned_series(hourly)                                        # 名义帕克螺旋方向的两个投影（见 evaluate_solar_activity_and_recurrence_increments）
    out["perp_excess24"] = past(pd.Series(q, index=hourly.index).where(good), 24, "max")
    out["par_deficit24"] = past(pd.Series(-p, index=hourly.index).where(good), 24, "max")
    return out


def recurrence_feature(dst, lead, window):
    """27 天前同一目标窗口内的最小 Dst。

    目标窗口是第 [i+lead, i+lead+window) 小时；27 天 = 648 小时之前的同一窗口是 [i+lead-648, i+lead+window-648)。
    rolling(window).min() 在第 k 个小时给出 [k-window+1, k] 的最小值；取 k = i+lead+window-649，即整体往后挪 649-lead-window 个小时。
    """
    return pd.Series(dst).rolling(window, min_periods=window // 2).min().shift(649 - lead - window).to_numpy()


def window_labels(n_hours, event_index, lead, window=WINDOW_H):
    """每个决策时刻 i 的标签：第 [i+lead, i+lead+window) 小时内是否有事件开始（窗口内任何一次合格的开始都算）。

    例：event_index = [100]，lead = 24，window = 24 -> i = 53 ... 76 的标签为 True
    """
    label = np.zeros(n_hours, dtype=bool)
    for h in event_index:
        lo, hi = max(h - lead - window + 1, 0), min(h - lead, n_hours - 1)
        if hi >= lo:
            label[lo:hi + 1] = True
    return label


# ======================================================================
# 第 3 步：模型
# ======================================================================
def fit_scores(kind, X, y, train, test, seeds=5):
    """在 train 行上训练，返回 (test 行的分数, test 行的概率)。

    输入  kind : "logistic" 或 "boosted"；X : 形状 (n, p)；y : 形状 (n,) 的 0/1
    逻辑回归：特征用训练期的均值和标准差标准化。梯度提升树：超参数事先固定，seeds 次有放回抽样训练后取平均。
    """
    if kind == "logistic":
        mean, sd = X[train].mean(axis=0), X[train].std(axis=0) + 1e-12
        model = LogisticRegression(max_iter=3000).fit((X[train] - mean) / sd, y[train])
        z = (X[test] - mean) / sd
        return model.decision_function(z), model.predict_proba(z)[:, 1]
    rows = np.where(train)[0]
    total = np.zeros(int(test.sum()))
    for seed in range(seeds):
        pick = np.random.default_rng(seed).choice(rows, len(rows), replace=True)
        model = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=40,
                                               random_state=seed).fit(X[pick], y[pick])
        total += model.predict_proba(X[test])[:, 1]
    return total / seeds, total / seeds


def fast_auc(scores, labels):
    """ROC-AUC = (正样本秩和 - n1(n1+1)/2) / (n1 n0)。相等的分数取平均秩。任一类为空时返回 NaN。"""
    n1 = int(labels.sum()); n0 = len(labels) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    ranks = stats.rankdata(scores)
    return float((ranks[labels].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def average_precision(scores, labels):
    """PR-AUC（平均精确率）：按分数从高到低排，每遇到一个正样本记一次当时的精确率，再取平均。"""
    order = np.argsort(-scores)
    hits = labels[order].astype(float)
    if hits.sum() == 0:
        return np.nan
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float((precision * hits).sum() / hits.sum())


def paired_bootstrap(models, labels, block, event_rows, event_windows, pairs, n_boot, seed=0, thin=THIN):
    """多个模型在同一批块重抽样上的 AUC、Brier 分数、同等告警占比下的事件命中率，以及配对差值。

    输入  models        : dict 模型名 -> (分数, 概率)，都是测试期的 (m,) 数组
          labels        : 形状 (m,) 的布尔标签
          block         : 形状 (m,) 的块编号
          event_rows    : 每次暴开始前 lead 小时那个决策时刻在这 m 行里的位置（"恰好提前 L 小时"的命中）
          event_windows : list，每次暴开始对应的有效决策时刻（T-L-24 h < t <= T-L）的行位置（"窗口内至少告警一次"的命中）
          pairs         : [(a, b), ...] 报告 a 减 b
    输出  dict：auc / brier / hit_strict / hit_window 的点估计与区间，以及 *_diff 的配对差值
    同等告警占比：每次重抽后，各模型的阈值按这次抽到的小时重新定，使告警恰好占 20%。
    """
    rng = np.random.default_rng(seed)
    blocks = np.unique(block)
    members = {b: np.where(block == b)[0] for b in blocks}
    thinned = {b: m[::thin] for b, m in members.items()}
    event_block = block[event_rows] if len(event_rows) else np.array([], int)
    window_block = np.array([block[w[-1]] for w in event_windows]) if event_windows else np.array([], int)

    def metrics(score, prob, rows, events, windows):
        threshold = np.quantile(score[rows], 1.0 - ALARM_FRACTION)
        y = labels[rows]
        strict = float((score[events] >= threshold).mean()) if len(events) else np.nan
        window = float(np.mean([(score[w] >= threshold).any() for w in windows])) if len(windows) else np.nan
        return fast_auc(score[rows], y), float(np.mean((prob[rows] - y) ** 2)), strict, window

    names = list(models)
    all_rows = np.arange(len(labels))
    point = {k: metrics(*models[k], all_rows, event_rows, event_windows) for k in names}
    boot = {k: [] for k in names}
    for _ in range(n_boot):
        drawn = rng.choice(blocks, len(blocks), replace=True)
        rows = np.concatenate([thinned[b] for b in drawn])
        events = np.concatenate([event_rows[event_block == b] for b in drawn]) if len(event_rows) else event_rows
        windows = [event_windows[j] for b in drawn for j in np.where(window_block == b)[0]]
        for k in names:
            boot[k].append(metrics(*models[k], rows, events, windows))
    interval = lambda v: [round(float(np.nanpercentile(v, 2.5)), 4), round(float(np.nanpercentile(v, 97.5)), 4)]
    out = {"n_events": int(len(event_rows)), "n_hours": int(len(labels)), "base_rate": round(float(labels.mean()), 4)}
    for j, metric in enumerate(("auc", "brier", "hit_strict", "hit_window")):
        out[metric] = {k: {"value": round(point[k][j], 4), "ci95": interval([b[j] for b in boot[k]])} for k in names}
        out[metric + "_diff"] = {f"{a} - {b}": {"value": round(point[a][j] - point[b][j], 4),
                                                "ci95": interval(np.array([x[j] for x in boot[a]]) - np.array([x[j] for x in boot[b]]))}
                                 for a, b in pairs}
    out["pr_auc"] = {k: round(average_precision(models[k][0], labels), 4) for k in names}
    return out


# ======================================================================
# 主流程
# ======================================================================
def main():
    hourly = load_hourly()
    n = len(hourly)
    dst = hourly["Dst"].to_numpy(float)
    storms = storm_onsets(dst)
    storms["time"] = hourly.index[storms["onset"].to_numpy()]
    shocks, _, _ = load_disturbances()
    shock_index = np.floor((shocks["time"] - EPOCH) / pd.Timedelta(hours=1)).astype(int).to_numpy()
    storms["shock_driven"] = [bool(((shock_index <= h) & (shock_index >= h - 36)).any()) for h in storms["onset"]]
    storms.to_csv(os.path.join(RESULTS_DIR, "storm_onsets.csv"), index=False)
    onset_index = storms["onset"].to_numpy()
    is_test_storm = (storms["time"] >= CALIBRATION_END).to_numpy()
    print(f"暴（Dst <= {STORM_DST:.0f} nT）共 {len(storms)} 次，其中开始后 72 h 内达到强暴 {int(storms['intense'].sum())} 次，"
          f"激波驱动 {int(storms['shock_driven'].sum())} 次；2017 年起 {int(is_test_storm.sum())} 次", flush=True)

    imf = pd.read_parquet(os.path.join(ROOT_DIR, "data", "proc", "omni_imf_hourly.parquet"))
    imf["time"] = pd.DatetimeIndex(imf["time"])
    features = feature_table(hourly, imf, onset_index)
    index = np.arange(n)
    is_test = np.asarray(hourly.index >= CALIBRATION_END)
    first_test = int(np.argmax(is_test))
    days = ((hourly.index - EPOCH) / pd.Timedelta(days=1)).to_numpy()
    blocks = {d: np.floor(days / d).astype(int) for d in (27, 54, 81)}
    dst_count24 = hourly["Dst"].rolling(24, min_periods=1).count().shift(1).to_numpy()     # 之前 24 个小时里有几个 Dst 值
    risk_strict = (features["dst_min24"] > STORM_DST).to_numpy() & (dst_count24 == 24)   # 之前 24 h 的 Dst 全有且都高于 -50 nT（主要风险集）
    risk_loose = (features["dst_last"] > STORM_DST).to_numpy()     # 只要求最近一小时高于 -50 nT（敏感性）
    _, high_stations, low_stations = spectral_series(hourly.index)
    out = {"config": {"storm_dst": STORM_DST, "intense_dst": INTENSE_DST, "follow_h": FOLLOW_H, "window_h": WINDOW_H,
                      "leads": list(LEADS), "primary_lead": PRIMARY_LEAD, "risk_set": "Dst > -50 nT throughout the preceding 24 h",
                      "dst_features": DST_FEATURES, "l1_features": L1_FEATURES, "season_features": SEASON_FEATURES,
                      "activity_features": ACTIVITY_FEATURES, "extended_features": EXTENDED_FEATURES, "cr_groups": CR_GROUPS,
                      "spectral_high_stations": high_stations, "spectral_low_stations": low_stations,
                      "n_boot": N_BOOT, "n_boot_secondary": N_BOOT_SECONDARY, "thin": THIN, "alarm_fraction": ALARM_FRACTION},
           "storms": {"n": int(len(storms)), "n_intense": int(storms["intense"].sum()),
                      "n_shock_driven": int(storms["shock_driven"].sum()), "n_test": int(is_test_storm.sum()),
                      "n_test_intense": int((storms["intense"] & is_test_storm).sum())},
           "by_lead": {}}

    near = DST_FEATURES + L1_FEATURES                                   # 近地基线（RAA 论文式）
    for lead in LEADS:
        table = features.copy()
        table["rec27"] = recurrence_feature(dst, lead, WINDOW_H)
        full = DST_FEATURES + L1_FEATURES + SEASON_FEATURES + ACTIVITY_FEATURES + ["rec27"]
        columns = full + EXTENDED_FEATURES + CR_FEATURES
        finite = np.isfinite(table[columns].to_numpy(float)).all(axis=1) & (index >= BURN_IN_H) & (index + lead + WINDOW_H <= n)
        y_all = window_labels(n, onset_index, lead)
        y_intense = window_labels(n, onset_index[storms["intense"].to_numpy()], lead)
        entry = {}
        for risk_name, risk in (("strict", risk_strict), ("loose", risk_loose)):
            usable = finite & risk
            train = usable & ~is_test & (index + lead + WINDOW_H + FOLLOW_H <= first_test)   # 训练标签窗口及其中暴的 72 h 随访都不越过 2017-01-01
            test = usable & is_test
            X = {"near": table[near].to_numpy(float), "near + CR": table[near + CR_FEATURES].to_numpy(float),
                 "full": table[full].to_numpy(float), "full + CR": table[full + CR_FEATURES].to_numpy(float),
                 "CR only": table[CR_FEATURES].to_numpy(float),
                 "full + AE/Kp": table[full + EXTENDED_FEATURES].to_numpy(float),
                 "full + AE/Kp + CR": table[full + EXTENDED_FEATURES + CR_FEATURES].to_numpy(float)}
            test_rows = np.where(test)[0]
            position = {row: k for k, row in enumerate(test_rows)}
            test_onsets = [h for h in onset_index if h >= first_test]
            event_rows = np.array([position[h - lead] for h in test_onsets if (h - lead) in position], dtype=int)
            event_windows = [np.array([position[t] for t in range(h - lead - WINDOW_H + 1, h - lead + 1) if t in position])
                             for h in test_onsets]
            event_windows = [w for w in event_windows if len(w)]
            labels = y_all[test]
            if risk_name == "strict":
                models = {f"logistic {k}": fit_scores("logistic", X[k], y_all, train, test) for k in X}
                models["boosted full"] = fit_scores("boosted", X["full"], y_all, train, test)
                models["boosted full + CR"] = fit_scores("boosted", X["full + CR"], y_all, train, test)
                pairs = (("logistic full + CR", "logistic full"), ("logistic near + CR", "logistic near"),
                         ("logistic full", "logistic near"), ("boosted full + CR", "boosted full"),
                         ("logistic full + AE/Kp + CR", "logistic full + AE/Kp"))
                result = paired_bootstrap(models, labels, blocks[27][test], event_rows, event_windows, pairs,
                                          N_BOOT if lead == PRIMARY_LEAD else N_BOOT_SECONDARY)
                result["n_train_hours"] = int(train.sum())
                result["climatology_train"] = round(float(y_all[train].mean()), 4)
                entry["strict"] = result
                if lead == PRIMARY_LEAD:
                    # 块长敏感性（主要终点）
                    entry["block_sensitivity"] = {}
                    for d in (54, 81):
                        r = paired_bootstrap({k: models[k] for k in ("logistic full", "logistic full + CR")}, labels,
                                             blocks[d][test], event_rows, event_windows,
                                             (("logistic full + CR", "logistic full"),), N_BOOT_SECONDARY)
                        entry["block_sensitivity"][f"{d}d"] = r["auc_diff"]["logistic full + CR - logistic full"]
                    # 宇宙线信息分层：在完整基线上只加一组；以及从完整宇宙线模型里去掉一组
                    layer_models = {"logistic full": models["logistic full"], "logistic full + CR": models["logistic full + CR"]}
                    for group, cols in CR_GROUPS.items():
                        layer_models[f"full + {group}"] = fit_scores("logistic", table[full + cols].to_numpy(float), y_all, train, test)
                        rest = [c for c in CR_FEATURES if c not in cols]
                        layer_models[f"full + CR - {group}"] = fit_scores("logistic", table[full + rest].to_numpy(float), y_all, train, test)
                    layer_pairs = tuple((f"full + {g}", "logistic full") for g in CR_GROUPS) + \
                        tuple(("logistic full + CR", f"full + CR - {g}") for g in CR_GROUPS)
                    entry["layers"] = paired_bootstrap(layer_models, labels, blocks[27][test], event_rows, event_windows,
                                                       layer_pairs, N_BOOT_SECONDARY)
                    # 保存测试期预测（画可靠性图）
                    pd.DataFrame({"time": hourly.index[test], "label": labels,
                                  "p_full": models["logistic full"][1], "p_full_cr": models["logistic full + CR"][1],
                                  "p_near": models["logistic near"][1], "p_near_cr": models["logistic near + CR"][1]}
                                 ).to_parquet(os.path.join(RESULTS_DIR, "primary_predictions.parquet"), index=False)
                # 强暴（开始后 72 h 内 <= -100 nT）作为正样本
                intense_models = {k: fit_scores("logistic", X[k.replace("logistic ", "")], y_intense, train, test)
                                  for k in ("logistic full", "logistic full + CR")}
                intense_onsets = [h for h in onset_index[storms["intense"].to_numpy()] if h >= first_test]
                intense_rows = np.array([position[h - lead] for h in intense_onsets if (h - lead) in position], dtype=int)
                intense_windows = [w for w in ([np.array([position[t] for t in range(h - lead - WINDOW_H + 1, h - lead + 1) if t in position])
                                                for h in intense_onsets]) if len(w)]
                entry["intense"] = paired_bootstrap(intense_models, y_intense[test], blocks[27][test], intense_rows, intense_windows,
                                                    (("logistic full + CR", "logistic full"),), N_BOOT_SECONDARY)
                # 按驱动：正样本只取某一类暴的窗口；只含另一类暴的窗口不参加评价
                entry["by_driver"] = {}
                for driver, mask in (("shock_driven", storms["shock_driven"].to_numpy()), ("other", ~storms["shock_driven"].to_numpy())):
                    y_driver = window_labels(n, onset_index[mask], lead)[test]
                    y_other = window_labels(n, onset_index[~mask], lead)[test]
                    keep = ~(y_other & ~y_driver)
                    remap = {row: k for k, row in enumerate(np.where(keep)[0])}
                    d_rows = np.array([remap[position[h - lead]] for h in onset_index[mask]
                                       if h >= first_test and (h - lead) in position and position[h - lead] in remap], dtype=int)
                    d_models = {k: (models[k][0][keep], models[k][1][keep]) for k in ("logistic full", "logistic full + CR")}
                    entry["by_driver"][driver] = paired_bootstrap(d_models, y_driver[keep], blocks[27][test][keep], d_rows, [],
                                                                  (("logistic full + CR", "logistic full"),), N_BOOT_SECONDARY)
            else:
                models = {f"logistic {k}": fit_scores("logistic", X[k], y_all, train, test) for k in ("full", "full + CR")}
                entry["loose"] = paired_bootstrap(models, labels, blocks[27][test], event_rows, event_windows,
                                                  (("logistic full + CR", "logistic full"),), N_BOOT_SECONDARY)
        out["by_lead"][str(lead)] = entry
        r = entry["strict"]
        auc, diff = r["auc"], r["auc_diff"]
        fmt = lambda key: f"{diff[key]['value']:+.4f} {diff[key]['ci95']}"
        print(f"L = {lead:3d} h | 测试 {r['n_hours']} 小时，{r['n_events']} 次暴，基率 {r['base_rate']:.3f} | 完整基线 {auc['logistic full']['value']:.3f}"
              f" -> +宇宙线 {auc['logistic full + CR']['value']:.3f}（{fmt('logistic full + CR - logistic full')}）| 近地基线 "
              f"{auc['logistic near']['value']:.3f} -> {auc['logistic near + CR']['value']:.3f}（{fmt('logistic near + CR - logistic near')}）"
              f"| 树 {auc['boosted full']['value']:.3f} -> {auc['boosted full + CR']['value']:.3f}（{fmt('boosted full + CR - boosted full')}）"
              f"| 只用宇宙线 {auc['logistic CR only']['value']:.3f} | 命中(20%,恰好L) {r['hit_strict']['logistic full']['value']:.3f} -> "
              f"{r['hit_strict']['logistic full + CR']['value']:.3f}（{r['hit_strict_diff']['logistic full + CR - logistic full']['value']:+.3f} "
              f"{r['hit_strict_diff']['logistic full + CR - logistic full']['ci95']}）| Brier 差 {r['brier_diff']['logistic full + CR - logistic full']['value']:+.5f}"
              f" | 宽风险集 {entry['loose']['auc_diff']['logistic full + CR - logistic full']['value']:+.4f}", flush=True)

    with open(os.path.join(RESULTS_DIR, "storm_forecast.json"), "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("已写出 storm_forecast.json")


if __name__ == "__main__":
    main()
