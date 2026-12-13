"""
analyze_forbush_decreases_and_storm_strength.py —— 到达前信号能不能给磁暴"分级"？宇宙线响应的是屏障的什么性质？
======================================================================

这个文件做什么
--------------
只在"确实有激波到达"的事件内部做分析（不涉及负样本），回答三个问题：

  问题 1（强度检验）  到达前的各向异性幅度 A1 与随后的磁暴强度 min Dst 有没有关系？
        拆成两步，避免"控制一个由预报对象本身切出来的变量"这种机械做法：
        (a) 发生：A1 能不能区分"随后有磁暴（min Dst <= -50 nT）"和"没有磁暴"的激波？  -> AUC
        (b) 分级：只看有磁暴的激波，A1 与 min Dst 的偏秩相关                           -> rho
  问题 2（阳性对照与检验力）  把一个"已知应该有关系"的量——到达后的福布什下降深度 D——
        原样放进同一套检验。如果 D 能通过而 A1 不能，说明检验有检出力，A1 的零结果才有意义。
        同时给出最小可检出的相关系数（80% 检验力）。
  问题 3（物理：屏障强度还是磁场方向）  激波后鞘区的两个性质：
            屏障强度  VB_max = max(V*|B|)        [mV/m]，与磁场朝哪边无关
            南向驱动  IVBs   = sum(V*Bs) dt      [mV/m h]，Bs = max(-Bz, 0)，只算南向
            方向比例  f_s    = IVBs / sum(V*|B|) dt，0 = 全北向，1 = 全南向
        （屏障强度取到达后 24 h，南向驱动与方向比例取到达后 72 h 的整个区间，不只是鞘区）
        预期：福布什下降深度 D 跟屏障强度走，与方向比例无关；min Dst 跟南向驱动走。
        这样"宇宙线关乎到达、不关乎强度"就有了本数据上的直接证据，而不只是引用文献。

提供的函数
----------
build_event_table(...)        每个激波一行：到达前特征、到达后 min Dst、福布什下降深度、鞘区量
boot_rho(...)                 偏秩相关 + 块自助法区间 + 最小可检出相关
boot_auc_within(...)          事件内部两组的 AUC + 块自助法区间
main()                        主流程

在工作包根目录运行
------------------
    python src/secondary/reproduce_secondary_analyses.py --data data --output 重算结果 --analysis after

产物
----
临时结果目录/intensity_physics.json
临时结果目录/event_table.csv           事件表（画图用）

符号与正负号
------------
min Dst [nT]：越负磁暴越强。D [%] > 0 表示计数下降。Bz 为 GSM，南向为负。
"A1 越大 -> 磁暴越强"对应 rho(A1, min Dst) < 0。
"""
import os
import sys
import json
import numpy as np
import pandas as pd

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)
from analysis_core import (RESULTS_DIR, EPOCH, POST, NSTA_MIN, load_hourly, load_disturbances, prepare_arrays,
                     window_features, window_index_range, is_isolated, calendar_block_id,
                     partial_spearman, bootstrap_statistic, auc_from_scores)

GUARDS_HERE = (0, 6, 12, 24)
STORM_DST = -50.0        # [nT] min Dst <= -50 算"有磁暴"
N_BOOT = 2000
SHEATH_HOURS = 24        # [h] 到达后 24 h 内取屏障强度的最大值


def build_event_table(arrays, shocks, all_times):
    """每个激波一行。

    输出 DataFrame，主要列：
        t_arr                     到达时刻
        A1_tau{g}, disp_tau{g}    守卫 g 小时的到达前窗口内 A1、离散度的最大值 [%]
        dst_pre_tau{g}            窗口最后 3 小时的平均 Dst [nT]（控制变量）
        A0drop_tau{g}             窗口内密度通道的最大下降量 [%]（控制变量）
        f107                      到达前 24 h 的 F10.7 平均（控制变量，代表太阳周期相位）
        min_dst                   到达后 72 h 内 Dst 最小值 [nT]
        storm                     min_dst <= -50
        fd_depth                  福布什下降深度 D = 到达前 24 h 的 A0 中位数 - 到达后 72 h 内 A0 最小值 [%]
        vb_max                    到达后 24 h 内 V*|B| 的最大值 [mV/m]
        ivbs                      到达后 72 h 内 V*Bs 之和 [mV/m h]
        south_fraction            f_s = sum(V*Bs) / sum(V*|B|)（到达后 72 h）
        isolated                  之前 5 天内没有别的扰动（与探测实验的主设计一致）
    """
    rows = []
    for _, shock in shocks.iterrows():
        t_arrival = shock["time"]
        arrival_index = int(np.floor((t_arrival - EPOCH) / pd.Timedelta(hours=1)))
        if arrival_index + POST >= arrays["n_hours"] or arrival_index < 24 * 40:
            continue
        post = slice(arrival_index, arrival_index + POST)
        dst_post = arrays["Dst"][post]
        if np.isfinite(dst_post).sum() < POST // 2:
            continue
        row = {"t_arr": t_arrival, "is_icme": bool(shock["is_icme"]),
               "min_dst": float(np.nanmin(dst_post)),
               "isolated": is_isolated(t_arrival, all_times, 5)}     # 与 compare_prearrival_and_reference_windows 主设计一致：之前 5 天内无其他扰动
        row["storm"] = row["min_dst"] <= STORM_DST

        # ---- 到达前各守卫的窗口特征 ----
        usable = True
        for g in GUARDS_HERE:
            t_decision = t_arrival - pd.Timedelta(hours=g)
            features = window_features(arrays, t_decision)
            if features is None:
                usable = False
                break
            first, last = window_index_range(t_decision)
            row[f"A1_tau{g}"] = features["A1"]
            row[f"disp_tau{g}"] = features["disp"]
            row[f"B_tau{g}"] = features["B"]
            row[f"A0drop_tau{g}"] = features["A0_drop"]
            row[f"dst_pre_tau{g}"] = float(np.nanmean(arrays["Dst"][last - 2:last + 1]))
            if g == 0:
                row["f107"] = float(np.nanmean(arrays["F107"][first:last + 1]))
                good = arrays["valid"][first:last + 1] > 0.5
                row["A0_pre_median"] = float(np.nanmedian(arrays["A0"][first:last + 1][good]))
        if not usable:
            continue

        # ---- 到达后的福布什下降深度 ----
        a0_post = arrays["A0"][post].copy()
        a0_post[arrays["valid"][post] < 0.5] = np.nan
        row["fd_depth"] = (row["A0_pre_median"] - float(np.nanmin(a0_post))
                           if np.isfinite(a0_post).sum() >= POST // 2 else np.nan)

        # ---- 鞘区量（到达后的 OMNI）----
        V, B, Bz = arrays["V"][post], arrays["B"][post], arrays["Bz"][post]
        vb = V * B * 1e-3                                   # [mV/m]
        vbs = V * np.maximum(-Bz, 0.0) * 1e-3               # 只算南向
        early = vb[:SHEATH_HOURS]
        row["vb_max"] = float(np.nanmax(early)) if np.isfinite(early).sum() >= SHEATH_HOURS // 2 else np.nan
        both = np.isfinite(vb) & np.isfinite(vbs)
        if both.sum() >= POST * 0.8:
            row["ivbs"] = float(vbs[both].sum())
            row["south_fraction"] = float(vbs[both].sum() / vb[both].sum())
        else:
            row["ivbs"], row["south_fraction"] = np.nan, np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def boot_rho(table, x, y, controls=(), n_boot=N_BOOT):
    """偏斯皮尔曼相关 + 27 天块自助法 95% 区间 + 最小可检出相关。

    输出 dict：rho、ci95、n、se（自助法标准差）、
               min_detectable = 2.8 * se：双侧 5% 显著性、80% 检验力下刚好能检出的 |rho|
               （1.96 + 0.84 = 2.8 个标准差）
    """
    columns = [x, y] + list(controls)
    data = table[columns + ["t_arr"]].dropna()
    values = data[columns].to_numpy(float)
    blocks = calendar_block_id(data["t_arr"])

    def statistic(idx):
        return partial_spearman(values[idx, 0], values[idx, 1],
                                [values[idx, j] for j in range(2, values.shape[1])] or None)[0]

    rho = statistic(np.arange(len(values)))
    boot = bootstrap_statistic(statistic, blocks, n_boot=n_boot)
    boot = boot[np.isfinite(boot)]
    se = float(boot.std(ddof=1))
    return {"rho": round(float(rho), 4), "ci95": [round(float(np.percentile(boot, 2.5)), 4),
                                                  round(float(np.percentile(boot, 97.5)), 4)],
            "n": int(len(values)), "se": round(se, 4), "min_detectable": round(2.8 * se, 3)}


def boot_auc_within(table, score, flag, n_boot=N_BOOT):
    """事件内部：score 能不能区分 flag 为真和为假的两组事件。输出 AUC、95% 区间、两组人数。"""
    data = table[[score, flag, "t_arr"]].dropna()
    scores = data[score].to_numpy(float)
    labels = data[flag].to_numpy(bool)
    blocks = calendar_block_id(data["t_arr"])

    def statistic(idx):
        return auc_from_scores(scores[idx][labels[idx]], scores[idx][~labels[idx]])

    auc = statistic(np.arange(len(scores)))
    boot = bootstrap_statistic(statistic, blocks, n_boot=n_boot)
    boot = boot[np.isfinite(boot)]
    return {"auc": round(float(auc), 4), "ci95": [round(float(np.percentile(boot, 2.5)), 4),
                                                  round(float(np.percentile(boot, 97.5)), 4)],
            "n_true": int(labels.sum()), "n_false": int((~labels).sum())}


def main():
    hourly = load_hourly()
    arrays = prepare_arrays(hourly)
    shocks, interfaces, all_times = load_disturbances()
    table = build_event_table(arrays, shocks, all_times)
    table.to_csv(os.path.join(RESULTS_DIR, "event_table.csv"), index=False)
    storms = table[table["storm"]]
    out = {"n_events": int(len(table)), "n_storm": int(table["storm"].sum()),
           "n_isolated": int(table["isolated"].sum()),
           "n_isolated_storm": int((table["isolated"] & table["storm"]).sum())}
    print(f"事件 {len(table)}，其中有磁暴 {out['n_storm']}，孤立 {out['n_isolated']}", flush=True)

    # ------------------------------------------------------------------
    # 问题 1：到达前 A1 / 离散度 与磁暴强度
    # ------------------------------------------------------------------
    out["pre_arrival"] = {}
    for g in GUARDS_HERE:
        controls = (f"dst_pre_tau{g}", "f107", f"A0drop_tau{g}")
        entry = {}
        for channel in ("A1", "disp", "B"):
            x = f"{channel}_tau{g}"
            entry[channel] = {
                "all_shocks_rho": boot_rho(table, x, "min_dst", controls),
                "occurrence_auc": boot_auc_within(table, x, "storm"),          # (a) 发生
                "within_storm_rho": boot_rho(storms, x, "min_dst", controls),  # (b) 分级
            }
        out["pre_arrival"][f"tau{g}"] = entry
        e = entry["A1"]
        print(f"tau={g:2d} h  A1: 全部 rho={e['all_shocks_rho']['rho']:+.3f} {e['all_shocks_rho']['ci95']}"
              f"  发生 AUC={e['occurrence_auc']['auc']:.3f} {e['occurrence_auc']['ci95']}"
              f"  暴内 rho={e['within_storm_rho']['rho']:+.3f} {e['within_storm_rho']['ci95']}"
              f" (n={e['within_storm_rho']['n']}, 最小可检出 {e['within_storm_rho']['min_detectable']})", flush=True)

    # ------------------------------------------------------------------
    # 问题 2：阳性对照 —— 到达后的福布什下降深度走同一套检验
    # ------------------------------------------------------------------
    controls0 = ("dst_pre_tau0", "f107", "A0drop_tau0")
    out["positive_control_fd_depth"] = {
        "all_shocks_rho": boot_rho(table, "fd_depth", "min_dst", controls0),
        "occurrence_auc": boot_auc_within(table, "fd_depth", "storm"),
        "within_storm_rho": boot_rho(storms, "fd_depth", "min_dst", controls0)}
    pc = out["positive_control_fd_depth"]
    print(f"阳性对照 D: 全部 rho={pc['all_shocks_rho']['rho']:+.3f} {pc['all_shocks_rho']['ci95']}"
          f"  发生 AUC={pc['occurrence_auc']['auc']:.3f}  暴内 rho={pc['within_storm_rho']['rho']:+.3f} "
          f"{pc['within_storm_rho']['ci95']}", flush=True)

    # ------------------------------------------------------------------
    # 问题 3：屏障强度 vs 磁场方向
    # ------------------------------------------------------------------
    physics = {}
    pairs = [("fd_depth", "vb_max", ()), ("fd_depth", "ivbs", ()), ("fd_depth", "south_fraction", ("vb_max",)),
             ("fd_depth", "min_dst", ()), ("fd_depth", "min_dst", ("vb_max",)),
             ("min_dst", "vb_max", ()), ("min_dst", "ivbs", ()), ("min_dst", "south_fraction", ("vb_max",)),
             ("min_dst", "ivbs", ("fd_depth",)),
             ("A1_tau0", "vb_max", ()), ("A1_tau0", "south_fraction", ("vb_max",)),
             ("A1_tau12", "vb_max", ()), ("A1_tau12", "south_fraction", ("vb_max",)),
             ("disp_tau0", "vb_max", ()), ("disp_tau12", "vb_max", ()),
             # 到达前 A1 与"随后到达的屏障强度"的关系，控制太阳周期相位与到达前的地磁/密度状态
             ("A1_tau12", "vb_max", ("f107", "dst_pre_tau12", "A0drop_tau12")),
             ("A1_tau0", "vb_max", ("f107", "dst_pre_tau0", "A0drop_tau0")),
             ("B_tau12", "vb_max", ("f107", "dst_pre_tau12", "A0drop_tau12"))]
    for x, y, controls in pairs:
        name = f"rho({x}, {y}" + (f" | {', '.join(controls)})" if controls else ")")
        physics[name] = boot_rho(table, x, y, controls)
        print(f"  {name:48s} {physics[name]['rho']:+.3f} {physics[name]['ci95']}  n={physics[name]['n']}", flush=True)
    out["barrier_vs_orientation"] = physics
    # ---- 同样的分析只在孤立事件上做，含到达前 A1 的关联 ----
    # 用的就是探测实验主设计（孤立 5 天）最终保留的那一批事件：读 compare_prearrival_and_reference_windows 存下的配对表，按到达时刻对上。
    # （只按"之前 5 天无扰动"挑会多出几十个事件——它们在主设计里因为窗口不合格、不宁静或配不上负样本被去掉了。
    #   机制检验和探测实验用同一批事件，两边的结论才能直接对照。）
    primary_pairs = pd.read_csv(os.path.join(RESULTS_DIR, "pairs_iso5_shock.csv"), parse_dates=["t_pos"])
    primary_times = set(pd.DatetimeIndex(primary_pairs["t_pos"]).tz_convert("UTC"))
    table["primary"] = [t in primary_times for t in pd.DatetimeIndex(table["t_arr"]).tz_convert("UTC")]
    out["n_isolated_by_rule_only"] = int(table["isolated"].sum())
    out["n_isolated"] = int(table["primary"].sum())
    out["n_isolated_storm"] = int((table["primary"] & table["storm"]).sum())
    assert table.loc[table["primary"], "isolated"].all(), "主设计的事件都应满足'之前 5 天无扰动'"
    isolated = table[table["primary"]]
    out["barrier_vs_orientation_isolated"] = {
        f"rho({x}, {y}" + (f" | {', '.join(c)})" if c else ")"): boot_rho(isolated, x, y, c, n_boot=1000)
        for x, y, c in pairs}
    isolated_storms = isolated[isolated["storm"]]
    out["pre_arrival_isolated"] = {}
    for g in GUARDS_HERE:
        controls = (f"dst_pre_tau{g}", "f107", f"A0drop_tau{g}")
        x = f"A1_tau{g}"
        out["pre_arrival_isolated"][f"tau{g}"] = {
            "all_shocks_rho": boot_rho(isolated, x, "min_dst", controls, n_boot=1000),
            "occurrence_auc": boot_auc_within(isolated, x, "storm", n_boot=1000),
            "within_storm_rho": boot_rho(isolated_storms, x, "min_dst", controls, n_boot=1000)}
    out["positive_control_fd_depth_isolated"] = {
        "all_shocks_rho": boot_rho(isolated, "fd_depth", "min_dst", controls0, n_boot=1000),
        "within_storm_rho": boot_rho(isolated_storms, "fd_depth", "min_dst", controls0, n_boot=1000)}
    e = out["pre_arrival_isolated"]["tau12"]
    print(f"孤立事件（n={len(isolated)}，其中有磁暴 {len(isolated_storms)}）tau=12 h: A1 发生 AUC={e['occurrence_auc']['auc']:.3f} "
          f"{e['occurrence_auc']['ci95']}  暴内 rho={e['within_storm_rho']['rho']:+.3f} {e['within_storm_rho']['ci95']} "
          f"(最小可检出 {e['within_storm_rho']['min_detectable']})；阳性对照暴内 rho="
          f"{out['positive_control_fd_depth_isolated']['within_storm_rho']['rho']:+.3f} "
          f"{out['positive_control_fd_depth_isolated']['within_storm_rho']['ci95']}", flush=True)
    for key in ("rho(A1_tau0, vb_max)", "rho(A1_tau12, vb_max)", "rho(A1_tau12, south_fraction | vb_max)",
                "rho(A1_tau12, vb_max | f107, dst_pre_tau12, A0drop_tau12)",
                "rho(B_tau12, vb_max | f107, dst_pre_tau12, A0drop_tau12)",
                "rho(fd_depth, vb_max)", "rho(fd_depth, south_fraction | vb_max)"):
        r = out["barrier_vs_orientation_isolated"][key]
        print(f"  孤立 {key:44s} {r['rho']:+.3f} {r['ci95']} n={r['n']} 最小可检出 {r['min_detectable']}", flush=True)

    with open(os.path.join(RESULTS_DIR, "intensity_physics.json"), "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("已写出 results/intensity_physics.json")

    # 物理检验：南向驱动越强磁暴越深（rho(min Dst, IVBs) 必须明显为负），否则 Bz 的符号或单位弄错了
    assert physics["rho(min_dst, ivbs)"]["rho"] < -0.3, "min Dst 与南向驱动 IVBs 应强负相关；检查 Bz 的符号"
    # 物理检验：福布什下降深度应随屏障强度增大
    assert physics["rho(fd_depth, vb_max)"]["rho"] > 0.2, "福布什下降深度应随 V*|B| 增大"


if __name__ == "__main__":
    main()
