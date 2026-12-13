"""
evaluate_continuous_event_alarms.py —— 连续时间的告警评估：真当成预警系统来用，效果如何
======================================================================

这个文件做什么
--------------
探测实验（compare_prearrival_and_reference_windows）比较的是"精心挑选的到达前窗口"和"精心挑选的无事窗口"。真实的预警系统
每个小时都要做决定，不能挑窗口。这里在全部小时上评估：

  每个整点 t（决策时刻）用之前 24 个完整小时的数据算一个分数 X(t)；X 超过阈值就"告警"。
  对每个激波到达时刻 t_a，看提前 L 小时的那个决策时刻 t_a - L 是否处于告警状态 -> 命中。

  指标
    告警时间占比 f     告警小时数 / 全部有效小时数。随机告警占 f 的时间，就能碰上 f 的事件。
    命中率 H           到达前 L 小时处于告警状态的激波比例
    技巧 H - f         随机告警为 0（Molchan 图上到对角线的距离）
    时间域 AUC         事件决策时刻的分数高于"随机一个小时"的分数的概率（0.5 = 随机）
    PPV 与基率         告警时"未来 24 h 内确有激波到达"的比例，与不看任何数据时的比例

  为了不"事后选阈值"：阈值在 2001-2016 年（训练期）按告警占比定好，在 2017-2026 年（测试期）评价。

  第二种做法（滚动分位数，TRAILING_DAYS = 90）：把每个分数换成"它在自己之前 90 天里排在百分之几"。
  告警规则变成"分数高于自己过去 90 天的第 80 百分位"。这是一个可以实时执行的规则，
  而且自动去掉了太阳周期的缓慢变化（活跃年份分数整体偏高、激波也多），与探测实验里的时间匹配是同一个道理。

  对照的分数（recency、f107_anom 是辅助对照：不靠宇宙线、实时可知）
    recency        距上一次扰动到达过去了多久（取负号，刚到过 = 高分）
    f107_anom      昨天的 F10.7 减去之前 81 天的平均
    A1、disp       宇宙线通道（加权台网拟合）
    B              L1 磁场强度
    dst_drop       最近 24 h 的 -min(Dst)：只说明"现在是不是已经在扰动中"，不含任何"前方"的信息
    A0_drop        密度通道的下降量：只说明"现在是不是处在一次福布什下降里"
  以及在训练期拟合的逻辑回归组合：
    state          dst_drop + A0_drop                       只知道当前状态
    state+L1       再加 B
    state+L1+CR    再加 A1 与 disp
  "state+L1+CR 比 state+L1 好多少"回答：在已经知道当前状态和 L1 的前提下，宇宙线还能多给多少。

提供的函数
----------
decision_table(hourly)                每个决策时刻的分数表
event_decision_index(times, lead)     各事件提前 lead 小时的决策时刻下标
future_arrival_label(n, times, lead)  每个决策时刻"未来 (lead, lead+24 h] 内是否有激波到达"
evaluate_score(...)                   一个分数的全部指标 + 块自助法区间
main()                                主流程

在工作包根目录运行
------------------
    python src/secondary/reproduce_secondary_analyses.py --data data --output 重算结果 --analysis short

产物
----
临时结果目录/continuous_alarm.json
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)
from analysis_core import (RESULTS_DIR, EPOCH, NSTA_MIN, BLOCK_D, CALIBRATION_END, W_PRE, MIN_VALID_HOURS,
                     load_hourly, load_disturbances, auc_from_scores)

LEADS = (0, 12, 24)                     # [h] 提前量 L
ALARM_FRACTIONS = (0.10, 0.20, 0.30)    # 训练期的告警时间占比
N_BOOT = 500
TRAILING_DAYS = 90                      # [天] 滚动分位数用的回看长度
RANK_ALARM_LEVELS = (0.90, 0.80, 0.70)  # 分位数高于这些值时告警（告警占比约 10%、20%、30%）
SCORES = ("A1", "disp", "B", "dst_drop", "A0_drop", "recency", "f107_anom")
MODELS = {"state": ("dst_drop", "A0_drop"),
          "state+L1": ("dst_drop", "A0_drop", "B"),
          "state+L1+CR": ("dst_drop", "A0_drop", "B", "A1", "disp")}
# 补充对照：不需要宇宙线就能实时知道的全部信息，对比再加上宇宙线三个量
#   recency    距上一次已编目扰动（激波或流界面）到达过去了多久：扰动成串出现，"刚到过一个"本身就有预报力
#   f107_anom  昨天的 F10.7 减去之前 81 天的平均：太阳这几天是否比平时活跃
MODELS["known"] = ("dst_drop", "B", "recency", "f107_anom")
MODELS["known+CR"] = ("dst_drop", "B", "recency", "f107_anom", "A1", "disp", "A0_drop")
INCREMENTS = (("state+L1+CR", "state+L1"), ("state+L1", "state"), ("known+CR", "known"))


def decision_table(hourly):
    """每个决策时刻的分数。

    输入 hourly : load_hourly() 的输出，第 i 行是小时戳 EPOCH + i h（覆盖 [h, h+1 h)）
    输出 DataFrame，第 i 行 = 决策时刻 EPOCH + i h，用的是小时戳 i-24 ... i-1（都已完整结束）：
        A1, disp   窗口内最大值（只用拟合台站数 >= 9 的小时，至少 12 个）
        B          窗口内最大值
        dst_drop   -min(Dst)
        A0_drop    -min(A0)
    rolling(24).max() 是"当前行及之前 23 行"的最大值；再 shift(1) 就变成"之前 24 行"，不含当前小时。
    """
    good = hourly["valid"] > 0.5
    table = pd.DataFrame(index=hourly.index)
    for channel in ("A1", "disp"):
        table[channel] = hourly[channel].where(good).rolling(W_PRE, min_periods=MIN_VALID_HOURS).max().shift(1)
    table["A0_drop"] = -hourly["A0"].where(good).rolling(W_PRE, min_periods=MIN_VALID_HOURS).min().shift(1)
    table["B"] = hourly["B"].rolling(W_PRE, min_periods=MIN_VALID_HOURS).max().shift(1)
    table["dst_drop"] = -hourly["Dst"].rolling(W_PRE, min_periods=MIN_VALID_HOURS).min().shift(1)
    return table


def event_decision_index(arrival_times, lead_hours):
    """各事件提前 lead 小时的决策时刻下标：不晚于 t_a - L 的最后一个整点。

    例：t_a = 12:30，L = 12 -> t_a - L = 00:30 -> 决策时刻 00:00。
    """
    hours = ((pd.DatetimeIndex(arrival_times) - pd.Timedelta(hours=lead_hours)) - EPOCH) / pd.Timedelta(hours=1)
    return np.floor(np.asarray(hours, float)).astype(int)


def future_arrival_label(n_hours, arrival_times, lead_hours):
    """每个决策时刻 t 的标签：(t + L, t + L + 24 h] 内是否有激波到达。

    输出 形状 (n_hours,) 的布尔数组。
    做法：对每个到达时刻 t_a，满足 t_a - L - 24 h <= t < t_a - L 的决策时刻都标为 True。
    """
    label = np.zeros(n_hours, dtype=bool)
    last = event_decision_index(arrival_times, lead_hours)         # 最后一个满足 t <= t_a - L 的整点
    for i in last:
        lo, hi = max(i - W_PRE + 1, 0), min(i, n_hours - 1)
        if hi >= lo:
            label[lo:hi + 1] = True
    return label


def evaluate_score(score, event_index, label, in_test, thresholds, block, n_boot=N_BOOT, seed=0):
    """一个分数在测试期的全部指标。

    输入
        score       : 形状 (n_hours,)，每个决策时刻的分数（越大越倾向告警）
        event_index : 形状 (n_events,)，各事件的决策时刻下标
        label       : 形状 (n_hours,)，未来 24 h 内是否有激波到达
        in_test     : 形状 (n_hours,)，是否属于测试期
        thresholds  : dict 告警占比 -> 阈值（在训练期定的）
        block       : 形状 (n_hours,)，每个小时的 27 天日历块编号
    输出 dict：time_auc 及区间；每个告警占比下的 f、H、H - f（及区间）、PPV、基率
    自助法：有放回地抽测试期的日历块，事件和小时一起抽。
    """
    valid = np.isfinite(score) & in_test
    events = event_index[(event_index >= 0) & (event_index < len(score))]
    events = events[valid[events]]
    out = {"n_events": int(len(events)), "n_hours": int(valid.sum()),
           "base_rate": round(float(label[valid].mean()), 4)}
    hour_scores = score[valid]
    out["time_auc"] = round(auc_from_scores(score[events], hour_scores), 4)

    # ---- 按块汇总，便于重采样 ----
    blocks = np.unique(block[valid])
    hours_by_block = {b: np.where(valid & (block == b))[0] for b in blocks}
    events_by_block = {b: events[block[events] == b] for b in blocks}
    rng = np.random.default_rng(seed)
    draws = [rng.choice(blocks, len(blocks), replace=True) for _ in range(n_boot)]
    # 时间域 AUC 的自助法：小时每 6 个取 1 个，省计算（相邻小时的分数高度相关，信息几乎不损失）
    boot_auc = []
    for drawn in draws:
        e = np.concatenate([events_by_block[b] for b in drawn])
        h = np.concatenate([hours_by_block[b][::6] for b in drawn])
        if len(e) and len(h):
            boot_auc.append(auc_from_scores(score[e], score[h]))
    out["time_auc_ci95"] = [round(float(np.percentile(boot_auc, 2.5)), 4), round(float(np.percentile(boot_auc, 97.5)), 4)]

    out["by_alarm_fraction"] = {}
    for fraction, threshold in thresholds.items():
        alarm = score >= threshold
        f = float(alarm[valid].mean())
        H = float(alarm[events].mean())
        ppv = float(label[valid & alarm].mean()) if (valid & alarm).any() else np.nan
        boot_skill = []
        for drawn in draws:
            e = np.concatenate([events_by_block[b] for b in drawn])
            h = np.concatenate([hours_by_block[b] for b in drawn])
            if len(e) and len(h):
                boot_skill.append(alarm[e].mean() - alarm[h].mean())
        out["by_alarm_fraction"][f"train_{int(round(fraction * 100))}pct"] = {
            "threshold": round(float(threshold), 4), "alarm_fraction_test": round(f, 4),
            "hit_rate": round(H, 4), "skill_H_minus_f": round(H - f, 4),
            "skill_ci95": [round(float(np.percentile(boot_skill, 2.5)), 4), round(float(np.percentile(boot_skill, 97.5)), 4)],
            "ppv": round(ppv, 4), "lift_over_base_rate": round(ppv / out["base_rate"], 3)}
    return out, np.asarray(boot_auc)


def main():
    hourly = load_hourly()
    shocks, interfaces, all_times = load_disturbances()
    table = decision_table(hourly)
    n_hours = len(table)
    # ---- 两个不靠宇宙线的对照分数（补充对照） ----
    # recency：每个决策时刻之前最近一次扰动到达距今多少小时（封顶 240），取负号，使"刚到过"对应高分。
    # np.searchsorted(a, x, side="left") 给出 a 中严格小于 x 的元素个数；减 1 就是"最近一个更早的扰动"的下标。
    decision_times = table.index.tz_convert("UTC").tz_localize(None).to_numpy("datetime64[ns]")
    last = np.searchsorted(all_times, decision_times, side="left") - 1
    hours_since = np.where(last >= 0, (decision_times - all_times[np.clip(last, 0, None)]) / np.timedelta64(1, "h"), 240.0)
    table["recency"] = -np.minimum(hours_since.astype(float), 240.0)
    # f107_anom：昨天的 F10.7 减去再之前 81 天的平均（shift 保证只用到过去的日值）
    table["f107_anom"] = hourly["F107"].shift(24) - hourly["F107"].rolling(81 * 24, min_periods=81 * 12).mean().shift(48)
    in_train = np.asarray(table.index < CALIBRATION_END)
    in_test = ~in_train
    days = ((table.index - EPOCH) / pd.Timedelta(days=1)).to_numpy()
    block = np.floor(days / BLOCK_D).astype(int)
    out = {"config": {"leads_h": list(LEADS), "alarm_fractions_train": list(ALARM_FRACTIONS),
                      "train": "2001-2016", "test": "2017-2026", "n_boot": N_BOOT,
                      "n_shocks_test": int((shocks["time"] >= CALIBRATION_END).sum())},
           "scores": {}, "models": {}, "increments": {}}

    for lead in LEADS:
        label = future_arrival_label(n_hours, shocks["time"], lead)
        event_index = event_decision_index(shocks["time"], lead)
        boot_store = {}

        # ------------------------------------------------------------------
        # 第 1 步：单个分数
        # ------------------------------------------------------------------
        for name in SCORES:
            score = table[name].to_numpy(float)
            train_values = score[in_train & np.isfinite(score)]
            thresholds = {f: float(np.quantile(train_values, 1.0 - f)) for f in ALARM_FRACTIONS}
            result, boot_store[name] = evaluate_score(score, event_index, label, in_test, thresholds, block)
            out["scores"][f"lead{lead}|{name}"] = result
            e20 = result["by_alarm_fraction"]["train_20pct"]
            print(f"L={lead:2d} h  {name:9s} 时间域AUC={result['time_auc']:.3f} {result['time_auc_ci95']}  "
                  f"占比 {e20['alarm_fraction_test']:.2f} 命中 {e20['hit_rate']:.2f} 技巧 {e20['skill_H_minus_f']:+.3f} "
                  f"{e20['skill_ci95']}  PPV {e20['ppv']:.3f}（基率 {result['base_rate']:.3f}）", flush=True)

        # ------------------------------------------------------------------
        # 第 2 步：逻辑回归组合（训练期拟合，测试期评价）
        # ------------------------------------------------------------------
        all_features = sorted({f for features in MODELS.values() for f in features})
        usable = np.isfinite(table[all_features].to_numpy(float)).all(axis=1)
        for model_name, features in MODELS.items():
            X = table[list(features)].to_numpy(float)
            mean = X[usable & in_train].mean(axis=0)
            sd = X[usable & in_train].std(axis=0)
            Z = (X - mean) / sd                                   # 用训练期的均值和标准差做标准化
            model = LogisticRegression(max_iter=500).fit(Z[usable & in_train], label[usable & in_train])
            score = np.full(n_hours, np.nan)
            score[usable] = model.decision_function(Z[usable])    # 线性组合的取值，越大越倾向"将有到达"
            train_values = score[in_train & np.isfinite(score)]
            thresholds = {f: float(np.quantile(train_values, 1.0 - f)) for f in ALARM_FRACTIONS}
            result, boot_store[model_name] = evaluate_score(score, event_index, label, in_test, thresholds, block)
            result["coefficients"] = {f: round(float(c), 4) for f, c in zip(features, model.coef_[0])}
            out["models"][f"lead{lead}|{model_name}"] = result
            e20 = result["by_alarm_fraction"]["train_20pct"]
            print(f"L={lead:2d} h  模型 {model_name:12s} 时间域AUC={result['time_auc']:.3f} {result['time_auc_ci95']}  "
                  f"命中 {e20['hit_rate']:.2f}（占比 {e20['alarm_fraction_test']:.2f}） 系数 {result['coefficients']}", flush=True)

        # ------------------------------------------------------------------
        # 第 3 步：增量 —— 同一批重采样下两个模型的时间域 AUC 之差
        # 注意：三个模型用的有效小时相同（usable），自助法的随机种子相同，所以抽到的块相同
        # ------------------------------------------------------------------
        for a, b in INCREMENTS:
            diff = boot_store[a] - boot_store[b]
            point = out["models"][f"lead{lead}|{a}"]["time_auc"] - out["models"][f"lead{lead}|{b}"]["time_auc"]
            out["increments"][f"lead{lead}: {a} - {b}"] = {
                "value": round(float(point), 4),
                "ci95": [round(float(np.percentile(diff, 2.5)), 4), round(float(np.percentile(diff, 97.5)), 4)]}
            print(f"L={lead:2d} h  增量 {a} - {b}: {point:+.4f} {out['increments'][f'lead{lead}: {a} - {b}']['ci95']}", flush=True)

    # ------------------------------------------------------------------
    # 第 4 步：滚动分位数版本（全时段、标定期之后分别评价）
    # rolling(...).rank(pct=True)：当前值在"包含自己的最近 N 行"里的百分位（0-1），只用到过去和当前
    # ------------------------------------------------------------------
    out["trailing_rank"] = {}
    window = 24 * TRAILING_DAYS
    ranks = {name: table[name].rolling(window, min_periods=window // 3).rank(pct=True).to_numpy(float)
             for name in SCORES}
    everything = np.ones(n_hours, dtype=bool)
    for lead in LEADS:
        label = future_arrival_label(n_hours, shocks["time"], lead)
        event_index = event_decision_index(shocks["time"], lead)
        for name in SCORES:
            thresholds = {1.0 - level: level for level in RANK_ALARM_LEVELS}     # 阈值就是分位数本身
            for era, mask in (("2001_2026", everything), ("2017_2026", in_test)):
                result, _ = evaluate_score(ranks[name], event_index, label, mask, thresholds, block)
                out["trailing_rank"][f"lead{lead}|{name}|{era}"] = result
            e = out["trailing_rank"][f"lead{lead}|{name}|2001_2026"]
            e20 = e["by_alarm_fraction"]["train_20pct"]
            print(f"滚动分位数 L={lead:2d} h {name:9s} 时间域AUC={e['time_auc']:.3f} {e['time_auc_ci95']}  "
                  f"占比 {e20['alarm_fraction_test']:.2f} 命中 {e20['hit_rate']:.3f} 技巧 {e20['skill_H_minus_f']:+.3f} "
                  f"{e20['skill_ci95']}  PPV {e20['ppv']:.3f}（基率 {e['base_rate']:.3f}）", flush=True)

    with open(os.path.join(RESULTS_DIR, "continuous_alarm.json"), "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("已写出 results/continuous_alarm.json")

    # 检验：随机分数的时间域 AUC 应约为 0.5（验证评价代码本身没有偏）
    rng = np.random.default_rng(1)
    random_score = rng.normal(size=n_hours)
    check, _ = evaluate_score(random_score, event_decision_index(shocks["time"], 12),
                              future_arrival_label(n_hours, shocks["time"], 12), in_test,
                              {0.2: float(np.quantile(random_score[in_train], 0.8))}, block, n_boot=50)
    assert abs(check["time_auc"] - 0.5) < 0.04, "随机分数的时间域 AUC 偏离 0.5，评价代码有偏"


if __name__ == "__main__":
    main()
