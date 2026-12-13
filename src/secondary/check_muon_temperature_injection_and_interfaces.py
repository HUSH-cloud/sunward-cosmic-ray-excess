"""
check_muon_temperature_injection_and_interfaces.py —— 四项处理与界面检验：温度效应、对流信号的响应、圣马蒂纽站的扩建、流界面按压缩区前缘对齐
======================================================================

这个文件做什么
--------------
使用 2006–2025 年四站 GMDN 数据估计下列四项敏感性。

  第 1 步  天顶角匹配的对比（温度效应）
           缪子计数的大气温度效应随天顶角变化，减去台站公共项去不掉这一部分。
           做法：只在天顶角相同的通道之间比（30 度一组：N、S、E、W；39 度：NE、NW、SE、SW；49 度：N2…；64 度：N3…），
           每组内"朝日锥 - 参照带"，再合并。如果同一组的通道温度项相同，这一部分在组内相减时抵消；
           这只是降低了温度效应作怪的可能，不能排除同一天顶角的通道之间仍有差别的大气效应。
           另算一个单位响应版（残差 = a_c - m）：两个通道减去的公共项完全相同，相同的加性温度项严格抵消。
  第 2 步  注入检验：一个已知的朝日一阶各向异性，经过整条处理链之后还剩多少？
           信号加在对数计数上，然后整条处理链（基线、公共项、残差、水平跳变保护）重走一遍，与不加信号的结果相减
           (a) 瞬变信号：随机挑 600 个 12 小时时段注入幅度 0.1% 的朝日各向异性，看 E_sun 的响应
           (b) 对流信号：注入理想的对流各向异性 (2 + gamma) V / c，得到它"应当"造成的 E_sun；
               在两者都有值的同一批到达窗口和参照窗口上比较"到达前减参照"的差；宁静小时把实测 E_sun 对它回归
               （斜率只是经验关系，不能解释成"数据里含多少对流成分"：扩散、梯度也随太阳风状态变）
           注入会改变 8% 筛选和水平跳变保护的掩码，所以同时报告注入前后有效小时的增减。
           标定系数 g_c 和各通道的权重（由原始计数的泊松误差定）在注入前后固定不变。
  第 3 步  圣马蒂纽站的扩建：由垂直通道的计数自动找出水平跳变的日期，去掉每次跳变后 60 天的数据，重算 E_sun
  第 4 步  流界面按压缩区前缘对齐：从界面往前找磁场增强的起点，守卫从这个起点算

提供的函数
----------
zenith_matched_excess(...)        第 1 步
load_log_counts(index, names)     读各通道的对数计数 ln N（注入检验的起点）
full_chain(log_counts, ...)       从 ln N 重走 process_gmdn_directional_channels 的整条处理链
sunward_excess_of(...)            ln N -> 整条处理链 -> E_sun
valid_hour_change(before, after)  注入前后有效小时的增减
detect_level_steps(station)       第 3 步
compression_leading_edges(...)    第 4 步
main()

在工作包根目录运行
------------------
    python src/secondary/reproduce_directional_event_analyses.py --data data --raw-gmdn /本地/GMDN年表 --output 重算结果 --analysis injection

产物
----
输出目录/muon_temperature_injection_and_interface_checks.json
"""
import os
import sys
import glob
import json
import numpy as np
import pandas as pd

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)
from analysis_core import PROC_DIR, RESULTS_DIR, EPOCH, load_hourly, load_disturbances, prepare_arrays, build_pairs
import process_gmdn_directional_channels as channels_module
import fit_muon_anisotropy_and_field_aligned_contrasts as index_module
import test_field_aligned_loss_cone_hypothesis as event_module
import check_field_aligned_contrast_robustness as checks
import analyze_sunward_muon_contrast as vector_module
import check_sunward_muon_contrast_robustness as review

ROOT_DIR = os.path.dirname(SRC_DIR)
N_BOOT = 2000
ZENITH_CLASSES = {"30": ("N", "S", "E", "W"), "39": ("NE", "NW", "SE", "SW"), "49": ("N2", "S2", "E2", "W2"), "64": ("N3", "S3", "E3", "W3")}
SPECTRAL_INDEX = 2.7                      # 宇宙线微分谱指数 gamma
LIGHT_SPEED_KM_S = 299792.458
INJECTED_PCT = 0.10                       # 瞬变注入信号的幅度 [%]
N_BURSTS, BURST_HOURS = 600, 12
STEP_LIMIT = 0.03                         # 垂直通道日中位计数前后 10 天之差超过 3% 记为一次水平跳变
STEP_EXCLUDE_DAYS = 60


# ======================================================================
# 第 1 步
# ======================================================================
def zenith_matched_excess(residual, weights, names, stations_of, angle):
    """只在天顶角相同的通道之间做"朝日锥 - 参照带"，再按方差倒数合并各组、各站。

    输入  residual, weights, angle : 形状 (T, C)；names : 通道全名（如 "Nagoya__N2"）；stations_of : (C,)
    输出  形状 (T,) [%]
    """
    inside = angle <= checks.BASE_CONE[1]
    reference = (angle >= checks.BASE_BAND[0]) & (angle <= checks.BASE_BAND[1])
    short_names = np.array([n.split("__")[1] for n in names])
    numerator, denominator = np.zeros(residual.shape[0]), np.zeros(residual.shape[0])
    for station in checks.MUON_STATIONS:
        for members in ZENITH_CLASSES.values():
            cols = np.where((stations_of == station) & np.isin(short_names, members))[0]
            if len(cols) < 2:
                continue
            mean_in, w_in = index_module.weighted_group_mean(residual[:, cols], weights[:, cols], inside[:, cols])
            mean_ref, w_ref = index_module.weighted_group_mean(residual[:, cols], weights[:, cols], reference[:, cols])
            usable = (w_in > 0) & (w_ref > 0)
            inverse_variance = np.where(usable, 1.0 / (1.0 / np.where(w_in > 0, w_in, 1.0) + 1.0 / np.where(w_ref > 0, w_ref, 1.0)), 0.0)
            numerator += inverse_variance * np.where(usable, mean_in - mean_ref, 0.0)
            denominator += inverse_variance
    return np.where(denominator > 0, numerator / np.where(denominator > 0, denominator, 1.0), np.nan)


# ======================================================================
# 第 2 步
# ======================================================================
def load_log_counts(index, names):
    """读各通道的对数计数 ln N（process_gmdn_directional_channels 存的）。输出 log_counts (T, C)。"""
    table = pd.read_parquet(os.path.join(ROOT_DIR, "data", "proc", "gmdn_channel_logcount.parquet")).set_index("time")
    table.index = pd.DatetimeIndex(table.index)
    return table.reindex(index)[names].to_numpy(float)


def full_chain(log_counts, stations_of, train, responses=None):
    """从对数计数重走 process_gmdn_directional_channels 的整条处理链，得到各通道的残差 e_c。

    输入  log_counts (T, C)：ln N；stations_of (C,)；train (T,)：标定期（2017 年以前）的布尔数组
          responses (C,) 或 None：各通道对公共项的响应 g_c。None 时按 process_gmdn_directional_channels 的做法用标定期回归出来（并返回）；
          注入检验里先不加信号走一遍得到 g_c，加信号时把这组 g_c 固定传进来（标定不应被注入的信号改变）。
    输出  residual (T, C) [%]、responses (C,)
    步骤与 process_gmdn_directional_channels 相同：27 天同世界时中位数基线 -> |a| > 8% 舍去 -> 台站公共项（中位数，至少 5 个通道）->
                        e = a - g m -> 水平跳变保护（e 的 48 h 尾随中位数绝对值 > 0.4% 的不用）
    注入检验把信号加在 ln N 上再调用本函数：中位数不是线性运算，不能对信号单独去基线后再相加。
    """
    anomaly = np.full(log_counts.shape, np.nan)
    for c in range(log_counts.shape[1]):
        anomaly[:, c] = 100.0 * (log_counts[:, c] - channels_module.trailing_same_hour_median(log_counts[:, c]))
    anomaly[np.abs(anomaly) > channels_module.MAX_ABS_ANOMALY_PCT] = np.nan
    residual = np.full(log_counts.shape, np.nan)
    fitted = np.full(log_counts.shape[1], np.nan)
    for station in checks.MUON_STATIONS:
        cols = np.where(stations_of == station)[0]
        block = pd.DataFrame(anomaly[:, cols])
        enough = block.notna().sum(axis=1) >= 5
        common = block.median(axis=1).where(enough).to_numpy()
        if responses is None:
            g = channels_module.common_mode_response(block, common, train)          # dict 列号 -> g_c
            fitted[cols] = [g[k] for k in block.columns]
        else:
            fitted[cols] = responses[cols]
        residual[:, cols] = block.to_numpy() - fitted[cols][None, :] * common[:, None]
    drift = pd.DataFrame(residual).rolling(channels_module.STEP_WINDOW_H, min_periods=24).median().shift(1).to_numpy()
    residual[np.abs(drift) > channels_module.STEP_LIMIT_PCT] = np.nan
    return residual, fitted


def valid_hour_change(before, after):
    """注入信号前后 E_sun 有效小时的变化（注入会改变 8% 筛选和水平跳变保护的掩码）。

    输入  before、after : 同样长度的两条 E_sun 序列
    输出  {"valid_before": 原来有效的小时数, "lost": 注入后变成缺测的, "gained": 注入后新出现的}
    """
    was, now = np.isfinite(before), np.isfinite(after)
    return {"valid_before": int(was.sum()), "lost": int((was & ~now).sum()), "gained": int((~was & now).sum())}


def sunward_excess_of(log_counts, responses, weights_full, stations_of, angle, train):
    """ln N -> 整条处理链（g_c 固定为 responses）-> E_sun。weights_full : 不带掩码的权重 (T, C)，残差缺测处在这里置零。"""
    residual, _ = full_chain(log_counts, stations_of, train, responses)
    return checks.cone_excess(residual, np.where(np.isfinite(residual), weights_full, 0.0), stations_of, angle)


# ======================================================================
# 第 3 步
# ======================================================================
def detect_level_steps(station):
    """由垂直通道的日中位计数找水平跳变：某天之后 10 天的中位数与之前 10 天的中位数（对数）相差超过 3%。

    输出  跳变日期列表（pandas.Timestamp，UTC），相邻不到 30 天的并成一个
    """
    files = sorted(glob.glob(os.path.join(ROOT_DIR, "data", "raw", "gmdn", f"{station}_*.txt")))
    counts = pd.concat([channels_module.parse_station_year(p) for p in files]).sort_index()
    daily = np.log(counts["V"]).resample("1D").median()
    before = daily.rolling(10, min_periods=5).median().shift(1)
    after = daily[::-1].rolling(10, min_periods=5).median()[::-1]
    jump = (after - before).abs()
    steps, last = [], None
    for day in jump.index[jump > STEP_LIMIT]:
        if last is None or (day - last).days > 30:
            steps.append(day)
        last = day
    return steps


# ======================================================================
# 第 4 步
# ======================================================================
def compression_leading_edges(hourly, interface_times, search_h=48, factor=1.3):
    """每个流界面之前的压缩区前缘：从界面往前，|B| 的 3 小时平均一直高于"界面前 96-48 h 的中位数的 1.3 倍"的最早时刻。

    输入  interface_times : 流界面时刻序列
    输出  DataFrame：interface、leading_edge、lead_h（前缘比界面早多少小时；界面处磁场没有增强的记 0）
    允许中间有不超过 2 个小时不满足条件；最多往前找 48 h。
    """
    field = hourly["B"].rolling(3, min_periods=2).mean().to_numpy(float)
    rows = []
    for t in interface_times:
        i = int(np.floor((t - EPOCH) / pd.Timedelta(hours=1)))
        base = np.nanmedian(field[max(i - 96, 0):max(i - 48, 1)])
        lead, misses = 0, 0
        for back in range(0, search_h + 1):
            value = field[i - back] if i - back >= 0 else np.nan
            if np.isfinite(value) and np.isfinite(base) and value >= factor * base:
                lead, misses = back, 0
            else:
                misses += 1
                if misses > 2:
                    break
        rows.append({"interface": t, "leading_edge": t - pd.Timedelta(hours=lead), "lead_h": lead})
    return pd.DataFrame(rows)


def main():
    hourly = load_hourly()
    index = hourly.index
    arrays = prepare_arrays(hourly)
    shocks, interfaces, all_times = load_disturbances()
    in_era = lambda t: (t >= event_module.GMDN_START) & (t < event_module.GMDN_END)
    shocks_era = shocks[in_era(shocks["time"])].reset_index(drop=True)
    icme_times = set(shocks_era.loc[shocks_era["is_icme"], "time"])

    names, stations_of, _ = index_module.muon_geometry()
    residual, weights, _, view_gse = checks.load_muon_inputs(index)
    angle = checks.pitch_angle(view_gse, vector_module.SUN_DIRECTION)
    cos_angle = np.cos(np.radians(angle))
    series = {"E_sun": checks.cone_excess(residual, weights, stations_of, angle)}

    # ---- 第 1 步 ----
    series["E_sun_zenith"] = zenith_matched_excess(residual, weights, names, stations_of, angle)
    # 单位响应版：残差 = a_c - m（各通道同样减去公共项）。同一天顶角的两个通道若有相同的温度项，相减后严格消去；
    # 用标定的 g_c 时两个通道减去的公共项略有不同，不能保证消干净
    residual_unit, weights_unit, _, _ = checks.load_muon_inputs(index, residual_file="gmdn_channel_residual_unit.parquet")
    series["E_sun_zenith_unit"] = zenith_matched_excess(residual_unit, weights_unit, names, stations_of, angle)
    del residual_unit, weights_unit

    # ---- 第 2 步 ----
    log_counts = load_log_counts(index, names)
    train = np.asarray(index < channels_module.CALIBRATION_END)
    sigma = pd.read_parquet(os.path.join(ROOT_DIR, "data", "proc", "gmdn_channel_sigma.parquet")).set_index("time")
    sigma.index = pd.DatetimeIndex(sigma.index)
    sigma = sigma.reindex(index)[names].to_numpy(float)
    weights_full = np.nan_to_num(1.0 / (sigma ** 2 + index_module.EXTRA_SIGMA_PCT ** 2), nan=0.0)
    # 先不加信号走一遍：得到 g_c，并核对重走的结果与 process_gmdn_directional_channels 存下来的残差算出的 E_sun 相同
    residual_again, responses = full_chain(log_counts, stations_of, train)
    recomputed = checks.cone_excess(residual_again, np.where(np.isfinite(residual_again), weights_full, 0.0), stations_of, angle)
    del residual_again
    same_hours = bool((np.isfinite(recomputed) == np.isfinite(series["E_sun"])).all())
    both = np.isfinite(recomputed) & np.isfinite(series["E_sun"])
    difference = float(np.max(np.abs(recomputed[both] - series["E_sun"][both])))
    assert same_hours and difference < 1e-9, f"不加信号时重走整条链得到的 E_sun 应与原值相同（最大差 {difference:.2e}，有效小时相同：{same_hours}）"
    print(f"== 第 2 步：不加信号重走整条链，E_sun 与原值的最大差 {difference:.1e}%（{int(both.sum())} 个小时）", flush=True)
    # (a) 瞬变信号：在随机挑的 12 小时时段里，给 ln N 加上幅度 0.1% 的朝日一阶各向异性（各通道乘以观测方向与日地连线夹角的余弦）
    rng = np.random.default_rng(0)
    era_hours = np.where(in_era(index))[0]
    burst = np.zeros(len(index), bool)
    for start in rng.choice(era_hours[:-BURST_HOURS], N_BURSTS, replace=False):
        burst[start:start + BURST_HOURS] = True
    transient = np.where(burst, INJECTED_PCT, 0.0)[:, None] * np.nan_to_num(cos_angle) / 100.0          # 加到 ln N 上的量
    with_transient = sunward_excess_of(log_counts + transient, responses, weights_full, stations_of, angle, train)
    response = (with_transient - series["E_sun"])[burst]
    transfer = response[np.isfinite(response)] / INJECTED_PCT
    mask_change = {"transient_burst_hours": valid_hour_change(series["E_sun"][burst], with_transient[burst])}
    del with_transient
    # (b) 对流信号：朝日方向的盈余 (2 + gamma) V / c，同样加到 ln N 上
    speed = hourly["V"].interpolate(limit=6).to_numpy(float)
    convective_amplitude = (2.0 + SPECTRAL_INDEX) * speed / LIGHT_SPEED_KM_S                                # 相对量（不是百分数）
    filled = np.nan_to_num(convective_amplitude, nan=float(np.nanmedian(convective_amplitude)))
    with_convective = sunward_excess_of(log_counts + filled[:, None] * np.nan_to_num(cos_angle), responses, weights_full,
                                        stations_of, angle, train)
    mask_change["convective_all_hours"] = valid_hour_change(series["E_sun"][in_era(index)], with_convective[in_era(index)])
    series["E_convective"] = with_convective - series["E_sun"]
    series["E_convective"][~np.isfinite(speed)] = np.nan
    quiet = in_era(index) & (hourly["Dst"].to_numpy() > -30) & np.isfinite(series["E_sun"]) & np.isfinite(series["E_convective"])
    slope = float(np.polyfit(series["E_convective"][quiet], series["E_sun"][quiet], 1)[0])

    # ---- 第 3 步 ----
    steps = detect_level_steps("SaoMartinho")
    masked = residual.copy()
    sms = np.where(stations_of == "SaoMartinho")[0]
    for day in steps:
        window = np.asarray((index >= day) & (index < day + pd.Timedelta(days=STEP_EXCLUDE_DAYS)))
        masked[np.ix_(window, sms)] = np.nan                       # np.ix_：这些小时、这些通道组成的子块
    masked_weights = np.where(np.isfinite(masked), weights, 0.0)
    series["E_sun_stepfree"] = checks.cone_excess(masked, masked_weights, stations_of, angle)
    series["E_sun_stepfree_sms"] = checks.cone_excess(masked, masked_weights, stations_of, angle, use_stations=("SaoMartinho",))
    series["E_sun_sms"] = checks.cone_excess(residual, weights, stations_of, angle, use_stations=("SaoMartinho",))

    # ---- 事件检验（孤立 5 天的激波，与正文相同）----
    pairs, _ = build_pairs(arrays, list(shocks_era["time"]), all_times, guards=event_module.SHORT_GUARDS, isolation_days=5)
    scored = checks.score_pairs(pairs, series)
    events = scored[(scored["tau"] == 0) & (scored["k"] == 0)]
    icme = set(events.loc[events["t_pos"].isin(icme_times), "event_id"])
    take = lambda table, keep: table if keep is None else table[table["event_id"].isin(keep)]
    out = {"config": {"zenith_classes": ZENITH_CLASSES, "injected_pct": INJECTED_PCT, "n_bursts": N_BURSTS, "burst_hours": BURST_HOURS,
                      "spectral_index": SPECTRAL_INDEX, "step_limit": STEP_LIMIT, "step_exclude_days": STEP_EXCLUDE_DAYS}}

    out["zenith_matched"] = {label: {name: review.near_entry(take(scored, keep), name) for name in ("E_sun", "E_sun_zenith", "E_sun_zenith_unit")}
                             for label, keep in (("all", None), ("icme", icme))}
    out["zenith_matched"]["coverage"] = round(float(np.isfinite(series["E_sun_zenith"][in_era(index)]).mean()), 3)
    z = out["zenith_matched"]
    print(f"== 第 1 步：天顶角匹配的对比  全部 {z['all']['E_sun_zenith']['value']:.3f} {z['all']['E_sun_zenith']['ci95']}（原 {z['all']['E_sun']['value']:.3f}）；"
          f"ICME {z['icme']['E_sun_zenith']['value']:.3f} {z['icme']['E_sun_zenith']['ci95']}（原 {z['icme']['E_sun']['value']:.3f}）；"
          f"单位响应版 全部 {z['all']['E_sun_zenith_unit']['value']:.3f} {z['all']['E_sun_zenith_unit']['ci95']}，ICME {z['icme']['E_sun_zenith_unit']['value']:.3f}", flush=True)

    at_zero = scored[scored["tau"] == 0]
    positive = at_zero[at_zero["k"] == 0]

    def common_window_difference(keep):
        """实测 E_sun 与理想对流项各自的"到达前减参照"（守卫 0），只用两个量都有值的同一批到达窗口和参照窗口。

        输出  ({"E_sun": 差 [%], "E_convective": 差 [%]}, 到达窗口数, 参照窗口数)
        """
        arrivals_table, references_table = take(positive, keep), take(at_zero, keep)
        arrivals_ok = np.isfinite(arrivals_table["pos_E_sun"]) & np.isfinite(arrivals_table["pos_E_convective"])
        references_ok = np.isfinite(references_table["neg_E_sun"]) & np.isfinite(references_table["neg_E_convective"])
        differences = {name: float(arrivals_table.loc[arrivals_ok, "pos_" + name].mean() - references_table.loc[references_ok, "neg_" + name].mean())
                       for name in ("E_sun", "E_convective")}
        return differences, int(arrivals_ok.sum()), int(references_ok.sum())

    common = {label: common_window_difference(keep) for label, keep in (("all", None), ("icme", icme))}
    out["injection"] = {"transfer_median": round(float(np.median(transfer)), 3),
                        "transfer_p10_p90": [round(float(np.percentile(transfer, 10)), 3), round(float(np.percentile(transfer, 90)), 3)],
                        "n_hours": int(len(transfer)),
                        "convective": {"auc": {label: review.near_entry(take(scored, keep), "E_convective") for label, keep in (("all", None), ("icme", icme))},
                                       "mean_difference_tau0_pct": {label: round(common[label][0]["E_convective"], 4) for label in common},
                                       "observed_difference_tau0_pct": {label: round(common[label][0]["E_sun"], 4) for label in common},
                                       "common_windows": {label: {"n_arrival_windows": common[label][1], "n_reference_windows": common[label][2]} for label in common},
                                       "regression_slope_quiet": round(slope, 4), "n_quiet_hours": int(quiet.sum())},
                        "valid_hour_change": mask_change}
    j = out["injection"]
    print(f"== 第 2 步：瞬变朝日各向异性的传递系数 中位 {j['transfer_median']:.2f}（10%-90%：{j['transfer_p10_p90']}，{j['n_hours']} 个小时）")
    print(f"   理想对流信号经同一处理链：到达前减参照 全部 {j['convective']['mean_difference_tau0_pct']['all']:+.4f}%，ICME {j['convective']['mean_difference_tau0_pct']['icme']:+.4f}%"
          f"（实测 E_sun：{j['convective']['observed_difference_tau0_pct']['all']:+.4f}%，{j['convective']['observed_difference_tau0_pct']['icme']:+.4f}%）；"
          f"它的 AUC 全部 {j['convective']['auc']['all']['value']:.3f}，ICME {j['convective']['auc']['icme']['value']:.3f}；"
          f"宁静小时实测对它的回归斜率 {j['convective']['regression_slope_quiet']:+.3f}", flush=True)
    print(f"   共同有效的窗口数：{j['convective']['common_windows']}；注入前后有效小时的变化：{j['valid_hour_change']}", flush=True)

    out["sao_martinho"] = {"detected_steps": [str(d.date()) for d in steps],
                           "all_stations": {label: {name: review.near_entry(take(scored, keep), name) for name in ("E_sun", "E_sun_stepfree")}
                                            for label, keep in (("all", None), ("icme", icme))},
                           "sao_martinho_only": {name: review.near_entry(scored, name) for name in ("E_sun_sms", "E_sun_stepfree_sms")}}
    s = out["sao_martinho"]
    print(f"== 第 3 步：圣马蒂纽的水平跳变 {s['detected_steps']}")
    print(f"   去掉每次跳变后 {STEP_EXCLUDE_DAYS} 天：四站 全部 {s['all_stations']['all']['E_sun_stepfree']['value']:.3f} {s['all_stations']['all']['E_sun_stepfree']['ci95']}，"
          f"ICME {s['all_stations']['icme']['E_sun_stepfree']['value']:.3f}；只用圣马蒂纽 {s['sao_martinho_only']['E_sun_stepfree_sms']['value']:.3f} "
          f"{s['sao_martinho_only']['E_sun_stepfree_sms']['ci95']}（原 {s['sao_martinho_only']['E_sun_sms']['value']:.3f}）", flush=True)

    # ---- 第 4 步 ----
    interface_times = interfaces.loc[in_era(interfaces["time"]), "time"]
    edges = compression_leading_edges(hourly, list(interface_times))
    out["interfaces"] = {"n": int(len(edges)), "median_lead_h": float(edges["lead_h"].median()), "fraction_with_compression": round(float((edges["lead_h"] > 0).mean()), 3)}
    cir_scored = {}
    for label, times in (("aligned_on_interface", edges["interface"]), ("aligned_on_leading_edge", edges["leading_edge"])):
        cir_pairs, _ = build_pairs(arrays, list(times), all_times, guards=event_module.LONG_GUARDS, isolation_days=7)
        cir_scored[label] = checks.score_pairs(cir_pairs, {"E_sun": series["E_sun"]})
        summary = event_module.band_summary(cir_scored[label], ["E_sun"], event_module.BANDS_LONG, n_boot=N_BOOT)["E_sun"]
        summary["n_events"] = int(cir_pairs["event_id"].nunique())
        out["interfaces"][label] = summary
        print(f"== 第 4 步：流界面 {label}（{summary['n_events']} 个）：近 {summary['near_0to6h']['value']:.3f} {summary['near_0to6h']['ci95']}  逐守卫 " +
              " ".join(f"{g}:{v['value']:.3f}" for g, v in summary["by_guard"].items()), flush=True)
    # 两种对齐方式各自通过筛选的界面不完全相同；这里只用两边都保留下来的界面（event_id 是界面在列表里的序号，两边一致）
    shared = set(cir_scored["aligned_on_interface"]["event_id"]) & set(cir_scored["aligned_on_leading_edge"]["event_id"])
    out["interfaces"]["common_events"] = {"n_events": len(shared)}
    for label, table in cir_scored.items():
        summary = event_module.band_summary(table[table["event_id"].isin(shared)], ["E_sun"], event_module.BANDS_LONG, n_boot=N_BOOT)["E_sun"]
        out["interfaces"]["common_events"][label] = summary
        print(f"   同一批 {len(shared)} 个界面，{label}：近 {summary['near_0to6h']['value']:.3f}  逐守卫 " +
              " ".join(f"{g}:{v['value']:.3f}" for g, v in summary["by_guard"].items()), flush=True)
    print(f"   压缩区前缘比界面早的小时数：中位 {out['interfaces']['median_lead_h']:.0f} h；{100 * out['interfaces']['fraction_with_compression']:.0f}% 的界面处磁场有增强")

    with open(os.path.join(RESULTS_DIR, "muon_temperature_injection_and_interface_checks.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("已写出 muon_temperature_injection_and_interface_checks.json")


if __name__ == "__main__":
    main()
