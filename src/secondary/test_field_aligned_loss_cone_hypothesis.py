"""
test_field_aligned_loss_cone_hypothesis.py —— 损失锥指标的事件检验：它在激波到达前升高吗？是"事件局部"的吗？
======================================================================

这个文件做什么
--------------
事先写定的主要假设 H1：
    缪子损失锥亏损的 6 小时平均（D6）在守卫 tau = 0-6 h 的平均 AUC > 0.5，
    并且"近（0-6 h）减 远（96-144 h）"> 0 —— 事件局部的前兆应当随守卫拉长而消失，与 A1 的持续性相反。

  第 1 步  样本：固定的配对规则（analysis_core.build_pairs），只是守卫更密；限制在有缪子数据的 2006-2025 年
           主设计 = 孤立 5 天（守卫 0-48 h）；延长设计 = 孤立 7 天（守卫到 144 h）；另有 ICME 相关到达与流界面
  第 2 步  每个（时刻, 守卫）取决策时刻之前 6 个完整小时的平均：缪子损失锥亏损、缪子沿磁场分量、中子监测器损失锥亏损、A1
  第 3 步  每个守卫的 AUC 与 27 天块自助法区间；近、中、远三段的平均及"近 - 远"的配对差
  第 4 步  叠加历元：到达前 72 h 到后 12 h，按俯仰角分档的平均残差（到达事件 减 匹配的参照时刻）

提供的函数
----------
window_mean(series, t_decision, hours, min_valid)   决策时刻之前 hours 个完整小时的平均
score_table(pairs, columns)                          给配对表的每一行算各分数
band_summary(scored, names, bands)                   各守卫与各守卫段的 AUC、区间、近 - 远
superposed_epoch(losscone, pairs)                    按俯仰角分档的叠加历元表
main()

在工作包根目录运行
------------------
    python src/secondary/reproduce_directional_event_analyses.py --data data --raw-gmdn /本地/GMDN年表 --output 重算结果 --analysis field

产物
----
输出目录/field_aligned_loss_cone_hypothesis_results.json
输出目录/pitch_epoch.csv        叠加历元（画图用）
"""
import os
import sys
import json
import numpy as np
import pandas as pd

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)
from analysis_core import (PROC_DIR, RESULTS_DIR, EPOCH, load_hourly, load_disturbances, prepare_arrays, build_pairs,
                     pairs_to_matrices, calendar_block_id, bootstrap_auc)

GMDN_START = pd.Timestamp("2006-03-01", tz="UTC")       # 科威特站 2006-03 开始观测，四站齐备
GMDN_END = pd.Timestamp("2026-01-01", tz="UTC")
SHORT_GUARDS = (0, 3, 6, 12, 24, 48)
LONG_GUARDS = (0, 3, 6, 12, 24, 48, 72, 96, 120, 144)
WINDOW_H, MIN_VALID = 6, 4                               # 主要窗口：决策时刻之前 6 个完整小时，至少 4 个有效
N_BOOT = 2000
BANDS_SHORT = {"near_0to6h": (0, 3, 6), "mid_12to24h": (12, 24), "day2_48h": (48,)}
BANDS_LONG = {"near_0to6h": (0, 3, 6), "mid_12to24h": (12, 24), "far_96to144h": (96, 120, 144)}
# 分数名 -> (逐小时序列的列名, 符号, 窗口小时数)。符号 -1 表示"值越小越像前兆"，取反后统一成越大越像
SCORES = {"D6_mu": ("D_mu", 1, 6), "xi6_mu": ("xi_par", -1, 6), "D6_nm": ("D_nm", 1, 6), "A1_6": ("A1", 1, 6),
          "D3_mu": ("D_mu", 1, 3), "D12_mu": ("D_mu", 1, 12), "D24_mu": ("D_mu", 1, 24), "xi_amp6": ("xi_amp", 1, 6)}
EPOCH_HOURS = np.arange(-72, 13)


def window_mean(series, t_decision, hours=WINDOW_H, min_valid=None):
    """决策时刻之前 hours 个完整小时的平均。

    输入  series : 形状 (T,) 的逐小时数组（下标 0 = EPOCH 所在小时）；t_decision : pandas.Timestamp
    输出  平均值；有效小时少于 min_valid（默认 hours 的三分之二）时返回 NaN
    只取"整个小时都在决策时刻之前"的小时戳：h + 1 h <= t_d（与 analysis_core.window_index_range 相同）。
    例：t_d = 12:00，hours = 6 -> 用小时戳 06:00 ... 11:00 这 6 个小时
    """
    min_valid = int(np.ceil(hours * 2 / 3)) if min_valid is None else min_valid
    last = int(np.floor((t_decision - EPOCH) / pd.Timedelta(hours=1) - 1.0 + 1e-9))
    first = last - hours + 1
    if first < 0 or last >= len(series):
        return np.nan
    values = series[first:last + 1]
    return float(np.nanmean(values)) if np.isfinite(values).sum() >= min_valid else np.nan


def score_table(pairs, columns):
    """给配对表的每一行补上正、负样本窗口的各个分数（列名 pos_<分数>、neg_<分数>）。

    输入  pairs : build_pairs 的输出；columns : dict 列名 -> 形状 (T,) 的逐小时数组
    """
    out = pairs[["event_id", "tau", "k", "t_pos", "t_neg"]].copy()
    cache = {}

    def scores_at(t_reference, tau):
        key = (t_reference, tau)
        if key not in cache:
            t_decision = t_reference - pd.Timedelta(hours=int(tau))
            cache[key] = {name: sign * window_mean(columns[col], t_decision, hours) for name, (col, sign, hours) in SCORES.items()}
        return cache[key]

    for side, column in (("pos", "t_pos"), ("neg", "t_neg")):
        rows = [scores_at(t, tau) for t, tau in zip(out[column], out["tau"])]
        for name in SCORES:
            out[f"{side}_{name}"] = [r[name] for r in rows]
    return out


def band_summary(scored, names, bands, n_boot=N_BOOT):
    """各分数在每个守卫、每个守卫段的 AUC 与区间，以及第一段减最后一段之差（同一批重抽样，配对）。

    输出 dict 分数 -> {"by_guard": {守卫: {"value", "ci95", "n"}}, 段名: {...}, "near_minus_last": {...}, "p_one_sided": ..}
    """
    groups = {}
    guards = sorted(scored["tau"].unique())
    for tau in guards:
        part = scored[scored["tau"] == tau]
        channels, times = {}, None
        for name in names:
            pos, neg, times = pairs_to_matrices(part, name)
            channels[name] = (pos, neg)
        groups[tau] = {"block": calendar_block_id(times), "channels": channels}
    point, boot = bootstrap_auc(groups, n_boot=n_boot, seed=0)
    interval = lambda v: [round(float(np.nanpercentile(v, 2.5)), 4), round(float(np.nanpercentile(v, 97.5)), 4)]
    out = {}
    band_names = list(bands)
    for name in names:
        entry = {"by_guard": {}}
        for tau in guards:
            pos = groups[tau]["channels"][name][0]
            entry["by_guard"][str(tau)] = {"value": round(float(point[(tau, name)]), 4), "ci95": interval(boot[(tau, name)]),
                                           "n": int(np.isfinite(pos).sum())}
        band_boot = {}
        for band, taus in bands.items():
            band_boot[band] = np.mean([boot[(t, name)] for t in taus], axis=0)
            entry[band] = {"value": round(float(np.mean([point[(t, name)] for t in taus])), 4), "ci95": interval(band_boot[band])}
        difference = band_boot[band_names[0]] - band_boot[band_names[-1]]
        entry["near_minus_last"] = {"value": round(entry[band_names[0]]["value"] - entry[band_names[-1]]["value"], 4),
                                    "ci95": interval(difference),
                                    "p_one_sided": round(float(np.mean(difference <= 0)), 4)}       # 单侧：差值 <= 0 的重抽样比例
        entry["p_near_above_half"] = round(float(np.mean(band_boot[band_names[0]] <= 0.5)), 4)
        out[name] = entry
    return out


def superposed_epoch(losscone, pairs):
    """按俯仰角分档的叠加历元：到达事件的平均 减 匹配参照时刻的平均。

    输入  losscone : 逐小时表（含 pa_mu_0..5、pa_nm_0..5、D_mu、D_nm、xi_par）；pairs : tau = 0 的配对行
    输出  DataFrame：每行一个（相对到达的小时, 量），列 event_mean、reference_mean、difference、n_events
    """
    columns = [c for c in losscone.columns if c.startswith("pa_")] + ["D_mu", "D_nm", "xi_par"]
    arrays = {c: losscone[c].to_numpy(float) for c in columns}
    event_times = pairs.drop_duplicates("event_id")["t_pos"]
    reference_times = pairs["t_neg"]

    def stack(times, column):
        base = np.floor(((pd.DatetimeIndex(times) - EPOCH) / pd.Timedelta(hours=1)).to_numpy()).astype(int)
        index = base[:, None] + EPOCH_HOURS[None, :]                    # (事件数, 相对小时数) 的下标表
        index = np.clip(index, 0, len(arrays[column]) - 1)
        return arrays[column][index]

    rows = []
    for column in columns:
        event, reference = stack(event_times, column), stack(reference_times, column)
        for j, hour in enumerate(EPOCH_HOURS):
            rows.append({"hour": int(hour), "quantity": column, "event_mean": float(np.nanmean(event[:, j])),
                         "reference_mean": float(np.nanmean(reference[:, j])),
                         "difference": float(np.nanmean(event[:, j]) - np.nanmean(reference[:, j])),
                         "event_sem": float(np.nanstd(event[:, j]) / np.sqrt(max(np.isfinite(event[:, j]).sum(), 1))),
                         "n_events": int(np.isfinite(event[:, j]).sum())})
    return pd.DataFrame(rows)


def main():
    hourly = load_hourly()
    losscone = pd.read_parquet(os.path.join(PROC_DIR, "muon_anisotropy_and_field_aligned_contrasts_hourly.parquet")).set_index("time")
    losscone.index = pd.DatetimeIndex(losscone.index)
    assert losscone.index.equals(hourly.index), "损失锥表与逐小时总表的时间网格不一致"
    columns = {c: losscone[c].to_numpy(float) for c in ("D_mu", "xi_par", "D_nm", "xi_amp")}
    columns["A1"] = hourly["A1"].where(hourly["valid"] > 0.5).to_numpy(float)
    arrays = prepare_arrays(hourly)
    shocks, interfaces, all_times = load_disturbances()
    in_era = lambda t: (t >= GMDN_START) & (t < GMDN_END)
    samples = {"shock": shocks.loc[in_era(shocks["time"]), "time"],
               "icme": shocks.loc[in_era(shocks["time"]) & shocks["is_icme"], "time"],
               "cir": interfaces.loc[in_era(interfaces["time"]), "time"]}
    names = list(SCORES)
    out = {"config": {"window_h": WINDOW_H, "min_valid": MIN_VALID, "n_boot": N_BOOT, "era": [str(GMDN_START.date()), str(GMDN_END.date())],
                      "scores": {k: {"series": v[0], "sign": v[1], "hours": v[2]} for k, v in SCORES.items()},
                      "primary": "D6_mu, iso5 shock: near_0to6h AUC > 0.5; iso7 shock: near minus far > 0"}}
    epoch_table = None
    for design, isolation_days, guards, bands in (("iso5", 5, SHORT_GUARDS, BANDS_SHORT), ("iso7", 7, LONG_GUARDS, BANDS_LONG)):
        for sample, times in samples.items():
            if design == "iso7" and sample == "icme":
                continue
            # ---- 第 1 步：配对样本（固定规则）----
            pairs, census = build_pairs(arrays, list(times), all_times, guards=guards, isolation_days=isolation_days)
            # ---- 第 2 步：各分数 ----
            scored = score_table(pairs, columns)
            # ---- 第 3 步：AUC 与区间 ----
            summary = band_summary(scored, names, bands)
            key = f"{design}|{sample}"
            out[key] = {"n_events": int(pairs["event_id"].nunique()), "census": census, "scores": summary}
            primary = summary["D6_mu"]
            print(f"== {key}：{out[key]['n_events']} 个事件", flush=True)
            for name in ("D6_mu", "xi6_mu", "D6_nm", "A1_6"):
                e = summary[name]
                first, last = list(bands)[0], list(bands)[-1]
                print(f"   {name:8s} 近 {e[first]['value']:.3f} {e[first]['ci95']}  {last} {e[last]['value']:.3f} {e[last]['ci95']}  "
                      f"近-远 {e['near_minus_last']['value']:+.3f} {e['near_minus_last']['ci95']} (p={e['near_minus_last']['p_one_sided']:.3f})  "
                      f"逐守卫 " + " ".join(f"{g}:{v['value']:.3f}" for g, v in e["by_guard"].items()), flush=True)
            if key == "iso5|shock":
                # ---- 第 4 步：叠加历元 ----
                epoch_table = superposed_epoch(losscone, pairs[pairs["tau"] == 0])
    epoch_table.to_csv(os.path.join(RESULTS_DIR, "pitch_epoch.csv"), index=False)
    with open(os.path.join(RESULTS_DIR, "field_aligned_loss_cone_hypothesis_results.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("已写出 field_aligned_loss_cone_hypothesis_results.json 与 pitch_epoch.csv")


if __name__ == "__main__":
    main()
