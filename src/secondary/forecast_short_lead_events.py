"""
forecast_short_lead_events.py —— 短提前量预报检验：加上缪子的方向信息，对"激波到达"和"地磁暴开始"的预报值多少？
======================================================================

这个文件做什么
--------------
事先写定的"预报主要终点"：
    逐小时预报"未来 12 h 内有已编目激波到达"（提前量 L = 0，窗口 W = 12 h），2006-2016 年训练、2017-2025 年检验，逻辑回归；
    完整参照（Dst 记录 + L1 + 季节 + 太阳活动 + 27 天重现 + 到达史）加与不加"缪子损失锥特征块"的 AUC 之差。
协议（特征、模型、块自助法）与 forecast_day_ahead_storm_onsets / forecast_disturbance_arrivals 完全相同，只是窗口短、时段限于有缪子数据的年份。

三种目标（命令行参数选择；每种写一个结果文件）
    arrival        窗口内有任何已编目激波到达（事先写定的主要终点在这里）
    icme_strict    窗口内有 ICME 相关的激波到达；不排除任何小时，窗口里只有非 ICME 到达的小时算作负样本（正文的到达目标）
    icme_arrival   同上，但窗口里只有非 ICME 到达的小时不参加训练和评价（"ICME 到达对比无到达背景"的条件性辨别，另行比较；
                   它用未来的结局定义了评价总体，不能当作业务预报的技巧）
    storm          窗口内有新的地磁暴开始（Dst <= -50 nT；参照里没有"到达史"两项，与 forecast_day_ahead_storm_onsets 相同）

特征块（都只用决策时刻之前的完整小时）
    muon_cone      （事先写定）沿实测磁场的锥内减参照带 D 的 3 / 6 / 12 小时平均、一阶各向异性沿磁场分量的 6 小时平均
    muon_selected  （按规则从训练期挑出）analyze_sunward_muon_contrast 在 2006-2016 年的事件检验里按固定规则入选的缪子量，各取 6 h 与 12 h 平均。
                   入选只用了训练期的数据，所以 2017-2025 年的检验仍然是样本外的；但这个块不是分析计划里事先写的
    nm_a1          中子监测器 A1（24 h 最大、24 h 平均、最近一小时）
    nm_all         全部 18 个中子监测器特征
    all_cr         nm_all + muon_selected


提供的函数
----------
muon_feature_table(hourly, selected)     逐小时的缪子特征
target_setup(kind, ...)                  某种目标的事件、风险集、参照特征、要排除的小时
evaluate(...)                            一个（提前量, 窗口）组合下各模型的前向检验
main()

在工作包根目录运行
------------------
    python src/secondary/reproduce_secondary_analyses.py --data data --output 重算结果 --analysis short

产物
----
输出目录/short_lead_forecast_<目标>.json
"""
import os
import sys
import json
import numpy as np
import pandas as pd

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)
from analysis_core import ROOT_DIR, PROC_DIR, RESULTS_DIR, EPOCH, CALIBRATION_END, load_hourly, load_disturbances
from forecast_day_ahead_storm_onsets import (STORM_DST, FOLLOW_H, N_BOOT, ALARM_FRACTION, DST_FEATURES, L1_FEATURES, SEASON_FEATURES, ACTIVITY_FEATURES, CR_FEATURES,
                                  storm_onsets, feature_table, recurrence_feature, window_labels, fit_scores, paired_bootstrap, past)
from forecast_disturbance_arrivals import arrival_history, ARRIVAL_FEATURES

MUON_START = pd.Timestamp("2006-04-01", tz="UTC")       # 科威特站 2006-03 开始；再留 27 天给尾随基线
MUON_END = pd.Timestamp("2026-01-01", tz="UTC")
PRIMARY = ("arrival", 0, 12)                             # 事先写定的主要终点：（目标, 提前量 L, 窗口 W）
CONFIGS = {"arrival": ((0, 12), (0, 6), (0, 24), (6, 12), (12, 12), (24, 24), (24, 12)),
           "icme_arrival": ((0, 12), (0, 6), (6, 12), (12, 12), (24, 24), (24, 12)),
           "icme_strict": ((0, 12), (0, 6), (6, 12), (12, 12), (24, 12)),
           "storm": ((0, 12), (0, 24), (12, 12), (24, 24), (6, 12), (24, 12))}
MUON_CONE = ["mu_D3", "mu_D6", "mu_D12", "mu_xipar6"]
NM_A1 = ["a1_max24", "a1_mean24", "a1_last"]
# analyze_sunward_muon_contrast 的量名 -> 它在逐小时表里的来源（文件, 列名）
SELECTED_SOURCE = {"E_sun": ("muon_sunward_and_antisunward_contrasts_hourly.parquet", "E_sun"), "amp": ("muon_anisotropy_and_field_aligned_contrasts_hourly.parquet", "xi_amp"),
                   "perp_amp": ("muon_anisotropy_and_field_aligned_contrasts_hourly.parquet", "xi_perp"), "xi_x": ("muon_anisotropy_and_field_aligned_contrasts_hourly.parquet", "xi_x"),
                   "xi_y": ("muon_anisotropy_and_field_aligned_contrasts_hourly.parquet", "xi_y"), "xi_z": ("muon_anisotropy_and_field_aligned_contrasts_hourly.parquet", "xi_z"),
                   "xi_par": ("muon_anisotropy_and_field_aligned_contrasts_hourly.parquet", "xi_par"), "E_field": ("muon_anisotropy_and_field_aligned_contrasts_hourly.parquet", "D_mu")}


def muon_feature_table(hourly, selected):
    """逐小时的缪子特征。第 i 行只用第 i-1 个小时及以前的数据。

    输入  hourly : load_hourly() 的输出；selected : analyze_sunward_muon_contrast 入选的量名列表
    输出  (DataFrame, muon_selected 这个块的列名列表)
    """
    tables = {}
    for file_name in ("muon_anisotropy_and_field_aligned_contrasts_hourly.parquet", "muon_sunward_and_antisunward_contrasts_hourly.parquet"):
        table = pd.read_parquet(os.path.join(PROC_DIR, file_name)).set_index("time")
        table.index = pd.DatetimeIndex(table.index)
        assert table.index.equals(hourly.index), f"{file_name} 与逐小时总表的时间网格不一致"
        tables[file_name] = table
    losscone = tables["muon_anisotropy_and_field_aligned_contrasts_hourly.parquet"]
    out = pd.DataFrame(index=hourly.index)
    for hours in (3, 6, 12):
        out[f"mu_D{hours}"] = past(losscone["D_mu"], hours, "mean")
    out["mu_xipar6"] = past(losscone["xi_par"], 6, "mean")
    selected_columns = []
    for name in selected:
        file_name, column = SELECTED_SOURCE[name]
        for hours in (6, 12):
            out[f"mu_{name}_{hours}"] = past(tables[file_name][column], hours, "mean")
            selected_columns.append(f"mu_{name}_{hours}")
    return out, selected_columns


def target_setup(kind, n, lead, window, table, dst, arrival_index, is_icme, onset_index):
    """某种目标在某个（提前量, 窗口）下的标签、风险集、参照特征、要排除的小时。

    输出 dict：
        y        : 形状 (n,) 的布尔标签
        events   : 目标事件所在的小时下标
        risk     : 形状 (n,)，True = 在风险集里
        exclude  : 形状 (n,)，True = 这一小时不参加训练和评价
        full     : 完整参照的列名
    """
    near = DST_FEATURES + L1_FEATURES
    base = near + SEASON_FEATURES + ACTIVITY_FEATURES + ["rec27"]
    no_arrival_24h = (table["hours_since_arrival"] >= 24).to_numpy()
    if kind == "arrival":
        return {"y": window_labels(n, arrival_index, lead, window), "events": arrival_index, "risk": no_arrival_24h,
                "exclude": np.zeros(n, bool), "full": base + ARRIVAL_FEATURES}
    if kind == "icme_arrival":
        y = window_labels(n, arrival_index[is_icme], lead, window)
        other = window_labels(n, arrival_index[~is_icme], lead, window)
        return {"y": y, "events": arrival_index[is_icme], "risk": no_arrival_24h, "exclude": other & ~y, "full": base + ARRIVAL_FEATURES}
    if kind == "icme_strict":
        # 更保守的定义：不排除任何小时；窗口里只有非 ICME 到达的小时算作负样本（实际业务中事先不知道来的是不是 ICME）
        return {"y": window_labels(n, arrival_index[is_icme], lead, window), "events": arrival_index[is_icme], "risk": no_arrival_24h,
                "exclude": np.zeros(n, bool), "full": base + ARRIVAL_FEATURES}
    quiet_24h = (pd.Series(dst).rolling(24, min_periods=24).min().shift(1) > STORM_DST).to_numpy()     # 之前 24 h 的 Dst 全有且都高于 -50 nT
    return {"y": window_labels(n, onset_index, lead, window), "events": onset_index, "risk": quiet_24h,
            "exclude": np.zeros(n, bool), "full": base}


def evaluate(table, setup, blocks, arrival_index, is_icme, kind, lead, window, index, is_test, first_test, block, n_boot):
    """一个（提前量, 窗口）组合下的前向检验。

    输入  table : 逐小时特征表；setup : target_setup 的输出；blocks : dict 块名 -> 列名
    输出  dict：paired_bootstrap 的结果（AUC、Brier、命中率及配对差）；目标是 arrival 时另有 ICME 子集的结果
    """
    n = len(table)
    near, full, y_all = DST_FEATURES + L1_FEATURES, setup["full"], setup["y"]
    every_block = sorted({f for cols in blocks.values() for f in cols})
    finite = np.isfinite(table[full + every_block].to_numpy(float)).all(axis=1)
    in_era = np.asarray((table.index >= MUON_START) & (table.index < MUON_END))
    usable = finite & in_era & setup["risk"] & ~setup["exclude"] & (index + lead + window <= n)
    train = usable & ~is_test & (index + lead + window + FOLLOW_H <= first_test)
    test = usable & is_test

    design = {"near": near, "full": full}
    for name, cols in blocks.items():
        design[f"full + {name}"] = full + cols
    design["near + muon_selected"] = near + blocks["muon_selected"]
    design["near + all_cr"] = near + blocks["all_cr"]
    design["muon only"] = blocks["muon_selected"]
    design["nm only"] = blocks["nm_all"]
    models = {name: fit_scores("logistic", table[cols].to_numpy(float), y_all, train, test) for name, cols in design.items()}
    pairs = tuple((f"full + {name}", "full") for name in blocks) + (
        ("near + muon_selected", "near"), ("near + all_cr", "near"), ("full", "near"), ("full + all_cr", "full + nm_all"))

    test_rows = np.where(test)[0]
    position = {row: k for k, row in enumerate(test_rows)}        # 小时下标 -> 它在测试行里的位置
    test_events = [h for h in setup["events"] if h >= first_test]
    event_rows = np.array([position[h - lead] for h in test_events if (h - lead) in position], dtype=int)
    # 每个事件对应的决策时刻：目标窗口 [t+L, t+L+W) 含有它的那些 t，即 h-L-W < t <= h-L。同时记下每个 t 比事件早多少小时
    event_windows, event_leads = [], []
    for h in test_events:
        times = [t for t in range(h - lead - window + 1, h - lead + 1) if t in position]
        if times:
            event_windows.append(np.array([position[t] for t in times]))
            event_leads.append(np.array([h - t for t in times]))
    labels = y_all[test]
    result = paired_bootstrap(models, labels, block[test], event_rows, event_windows, pairs, n_boot)
    result["n_train_hours"], result["n_train_positive"] = int(train.sum()), int(y_all[train].sum())
    # "窗口内至少告警一次"的命中率（hit_window）以这些事件为分母；n_events 是"恰好提前 L 小时那个决策时刻可用"的事件数，两者不同
    result["n_events_window"] = len(event_windows)
    # 首次告警比事件早多少小时（告警阈值 = 测试期分数的 80% 分位，即告警占 20% 的小时）
    result["alarm_lead"] = {}
    for name in ("full", "full + muon_selected", "full + all_cr"):
        score = models[name][0]
        threshold = np.quantile(score, 1.0 - ALARM_FRACTION)
        first = np.array([leads[score[rows] >= threshold].max() if (score[rows] >= threshold).any() else np.nan
                          for rows, leads in zip(event_windows, event_leads)], dtype=float)
        result["alarm_lead"][name] = {"n_warned": int(np.isfinite(first).sum()),
                                      "median_first_alarm_h": round(float(np.nanmedian(first)), 1) if np.isfinite(first).any() else None,
                                      "fraction_warned_6h_ahead": round(float(np.mean(np.nan_to_num(first, nan=-1.0) >= 6.0)), 4)}

    if kind == "arrival":
        # ---- 次要：同一个模型只在 ICME 相关的到达上评价（其他到达的窗口不参加评价）----
        y_icme = window_labels(n, arrival_index[is_icme], lead, window)[test]
        y_other = window_labels(n, arrival_index[~is_icme], lead, window)[test]
        keep = ~(y_other & ~y_icme)
        remap = {row: k for k, row in enumerate(np.where(keep)[0])}
        rows = np.array([remap[position[h - lead]] for h in arrival_index[is_icme]
                         if h >= first_test and (h - lead) in position and position[h - lead] in remap], dtype=int)
        chosen = ["full"] + [f"full + {name}" for name in blocks]
        sub_models = {k: (models[k][0][keep], models[k][1][keep]) for k in chosen}
        result["icme_only"] = paired_bootstrap(sub_models, y_icme[keep], block[test][keep], rows, [],
                                               tuple((k, "full") for k in chosen[1:]), n_boot)
    return result


def main():
    kinds = sys.argv[1:] if len(sys.argv) > 1 else list(CONFIGS)
    assert all(k in CONFIGS for k in kinds), f"目标只能是 {list(CONFIGS)}"
    hourly = load_hourly()
    n = len(hourly)
    dst = hourly["Dst"].to_numpy(float)
    onset_index = storm_onsets(dst)["onset"].to_numpy()
    shocks, _, _ = load_disturbances()
    shock_hour = np.floor((shocks["time"] - EPOCH) / pd.Timedelta(hours=1)).astype(int).to_numpy()
    arrival_index = np.unique(shock_hour)                        # np.unique：去重并排序
    is_icme = np.array([bool(shocks.loc[shock_hour == h, "is_icme"].any()) for h in arrival_index])
    imf = pd.read_parquet(os.path.join(ROOT_DIR, "data", "proc", "omni_imf_hourly.parquet"))
    imf["time"] = pd.DatetimeIndex(imf["time"])
    with open(os.path.join(RESULTS_DIR, "sunward_muon_contrast_results.json")) as f:
        selected = list(json.load(f)["candidates"])              # 训练期（2006-2016）事件检验里按规则入选的缪子量
    muon_table, selected_columns = muon_feature_table(hourly, selected)
    features = feature_table(hourly, imf, onset_index).join(muon_table)
    blocks = {"muon_cone": MUON_CONE, "muon_selected": selected_columns, "nm_a1": NM_A1, "nm_all": CR_FEATURES,
              "all_cr": CR_FEATURES + selected_columns}
    # 敏感性对照：改正名古屋通道标签之后，筛选规则多选入了沿磁场的锥对比 E_field。
    # 这里另设一个不含它的块（即改正之前入选的那四个量，但用改正后的数据），用来区分"标签改正"和"特征集合变了"各自的影响。
    # 它是 muon_selected 的子集，不改变可用的小时，也不参与任何结论的挑选。
    if "E_field" in selected:
        blocks["muon_selected_no_field"] = [c for c in selected_columns if not c.startswith("mu_E_field_")]
    index = np.arange(n)
    is_test = np.asarray(hourly.index >= CALIBRATION_END)
    first_test = int(np.argmax(is_test))
    block = np.floor(((hourly.index - EPOCH) / pd.Timedelta(days=1)).to_numpy() / 27).astype(int)
    print(f"muon_selected 块由 analyze_sunward_muon_contrast 入选的量组成：{selected}", flush=True)

    for kind in kinds:
        out_path = os.path.join(RESULTS_DIR, f"short_lead_forecast_{kind}.json")
        out = {"config": {"kind": kind, "primary": {"kind": PRIMARY[0], "lead_h": PRIMARY[1], "window_h": PRIMARY[2]},
                          "train": "2006-04 to 2016", "test": "2017 to 2025", "blocks": blocks, "selected_quantities": selected,
                          "prespecified_blocks": ["muon_cone", "nm_a1"], "n_boot": N_BOOT}, "by_config": {}}
        if os.path.exists(out_path):                              # 已经算过的配置不重算（特征块没变才沿用）
            with open(out_path) as f:
                previous = json.load(f)
            if previous["config"]["blocks"] == blocks:
                out["by_config"] = previous["by_config"]
        for lead, window in CONFIGS[kind]:
            if f"L{lead}_W{window}" in out["by_config"]:
                print(f"== {kind}  L = {lead} h, W = {window} h：已有结果，跳过", flush=True)
                continue
            table = features.copy()
            table["rec27"] = recurrence_feature(dst, lead, window)
            table["hours_since_arrival"], table["rec27_arrivals"] = arrival_history(n, arrival_index, lead, window)
            setup = target_setup(kind, n, lead, window, table, dst, arrival_index, is_icme, onset_index)
            result = evaluate(table, setup, blocks, arrival_index, is_icme, kind, lead, window, index, is_test, first_test, block, N_BOOT)
            out["by_config"][f"L{lead}_W{window}"] = result
            auc, diff, hit, hit_diff = result["auc"], result["auc_diff"], result["hit_window"], result["hit_window_diff"]
            print(f"== {kind}  L = {lead} h, W = {window} h：训练 {result['n_train_hours']} 小时（正样本 {result['n_train_positive']}），"
                  f"检验 {result['n_hours']} 小时，{result['n_events']} 个事件，基率 {result['base_rate']:.3f}")
            print(f"   近地参照 {auc['near']['value']:.3f}  完整参照 {auc['full']['value']:.3f} {auc['full']['ci95']}  "
                  f"只用缪子 {auc['muon only']['value']:.3f} {auc['muon only']['ci95']}  只用中子监测器 {auc['nm only']['value']:.3f}")
            for name in blocks:
                key = f"full + {name} - full"
                print(f"   完整参照 + {name:13s} AUC {diff[key]['value']:+.4f} {diff[key]['ci95']}   "
                      f"命中率(20% 告警) {hit['full']['value']:.3f} -> {hit['full + ' + name]['value']:.3f}（{hit_diff[key]['value']:+.3f} {hit_diff[key]['ci95']}）", flush=True)
            for key in ("near + muon_selected - near", "near + all_cr - near"):
                print(f"   {key:28s} AUC {diff[key]['value']:+.4f} {diff[key]['ci95']}")
            if "icme_only" in result:
                print("   同一模型只在 ICME 到达上评价： " + "；".join(f"{k.split(' - ')[0][7:]} {v['value']:+.4f} {v['ci95']}"
                                                                     for k, v in result["icme_only"]["auc_diff"].items()), flush=True)
        with open(out_path, "w") as f:
            json.dump(out, f, indent=1, ensure_ascii=False)
        print(f"已写出 short_lead_forecast_{kind}.json", flush=True)


if __name__ == "__main__":
    main()
