"""目录：论文的事件/参照抽样、完整小时记分与 27 日块自助比较。

load_hourly、load_disturbances 读取 UTC 连续观测、到达清单和流界面清单。
build_pairs 从隔离且满足质量和宁静条件的候选，按相同世界时生成参照；score_pairs 取缪子六个完整小时。
band_summary 利用同一组日历块给每个间隔和近减远差估计区间；primary_test 给历史独立时期的单侧判据。
本模块由 reproduce_primary_results.py 调用，详细入参与返回见各函数。研究的事件抽样与自助实现保留原来的种子、公式和原始时标。
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

W_PRE = 24            # [h] 到达前窗口长度
POST = 72             # [h] 到达后考察时长
NSTA_MIN = 9          # 每小时拟合至少 9 个台站才使用
COND_MAX = 6.0        # 拟合的条件数上限。有因纽维克（唯一朝西的站）时条件数约 3.5-3.8，
                      # 没有它时约 8.3-8.6、A1 的宁静噪声几乎翻倍；取 6 把这两种情况分开
MIN_VALID_HOURS = 12  # 窗口内至少 12 个合格小时
BLOCK_D = 27          # [天] 自助法块长 = 一个太阳自转周
QUIET_MIN_DST = -50.0  # [nT] 宁静判据：窗口内 Dst 最小值必须高于它
GUARDS = (0, 3, 6, 12, 24, 48)                       # [h] 论文里报告的守卫
EPOCH = pd.Timestamp("2001-01-01", tz="UTC")              # 逐小时网格的起点

GMDN_START = pd.Timestamp("2006-03-01", tz="UTC")       # 科威特站 2006-03 开始观测，四站齐备
GMDN_END = pd.Timestamp("2026-01-01", tz="UTC")
SHORT_GUARDS = (0, 3, 6, 12, 24, 48)
LONG_GUARDS = (0, 3, 6, 12, 24, 48, 72, 96, 120, 144)
WINDOW_H, MIN_VALID = 6, 4                               # 主要窗口：决策时刻之前 6 个完整小时，至少 4 个有效
N_BOOT = 2000
BANDS_SHORT = {"near_0to6h": (0, 3, 6), "mid_12to24h": (12, 24), "day2_48h": (48,)}
BANDS_LONG = {"near_0to6h": (0, 3, 6), "mid_12to24h": (12, 24), "far_96to144h": (96, 120, 144)}

NEAR_GUARDS = (0, 3, 6)
SAMPLE_START = pd.Timestamp("2001-01-01", tz="UTC")
SAMPLE_END = pd.Timestamp("2006-01-01", tz="UTC")

def load_hourly(data_directory):
    """逐小时总表：17 站各向异性 + OMNI。

    输出 DataFrame，索引为逐小时 UTC（小时戳 h 表示 [h, h+1h) 的平均），主要列：
        A0, A1, disp, n_sta             加权谐波拟合（含 kappa）
        A1_legacy, disp_raw             单位密度响应拟合（kappa = 1）与原始离散度，用于对比
        A1_low, disp_low, n_low         只用低截止刚度台站的拟合
        Dst, B, V, Bz, Pdyn, F107       OMNI
        valid                           1 = 合格小时（台站数 >= 9 且条件数 <= COND_MAX），0 = 不合格
    """
    aniso = pd.read_parquet(os.path.join(data_directory, "neutron_monitor_anisotropy_hourly.parquet")).set_index("time")
    aniso.index = pd.DatetimeIndex(aniso.index)
    omni = pd.read_parquet(os.path.join(data_directory, "omni_hourly_2001_2026.parquet")).set_index("time")
    omni.index = pd.DatetimeIndex(omni.index)
    keep = [c for c in ["Dst", "B", "V", "Bz", "Pdyn", "F107", "n", "R_sunspot"] if c in omni.columns]   # n = 质子数密度
    hourly = aniso.join(omni[keep], how="left")
    # 合格小时：至少 9 个台站参与拟合，且拟合的条件数不超过 COND_MAX（即朝西的方向有台站在看）
    hourly["valid"] = ((hourly["n_sta"] >= NSTA_MIN) & (hourly["cond"] <= COND_MAX)).astype(float)
    return hourly


def load_disturbances(data_directory):
    """读入激波表与 CIR 流界面表。

    输出
        shocks     : DataFrame，列 time（到达时刻，UTC）、source、is_icme（Richardson-Cane 表里有对应 ICME）
        interfaces : DataFrame，列 time（流界面时刻）
        all_times  : numpy datetime64 数组，两者合并后排序，用来判断"附近有没有扰动"
    """
    shocks = pd.read_csv(os.path.join(data_directory, "merged_interplanetary_disturbance_arrivals.csv"))
    shocks["time"] = pd.to_datetime(shocks["time"], utc=True)
    shocks = shocks.sort_values("time").reset_index(drop=True)
    shocks["is_icme"] = shocks["rc_icme_start"].notna()
    interfaces = pd.read_csv(os.path.join(data_directory, "stream_interfaces.csv"))
    interfaces["time"] = pd.to_datetime(interfaces["time"], utc=True)
    interfaces = interfaces.sort_values("time").reset_index(drop=True)
    all_times = np.sort(np.r_[shocks["time"].values, interfaces["time"].values])
    return shocks, interfaces, all_times


def prepare_arrays(hourly):
    """把总表的列转成 numpy 数组，窗口用整数下标切片，比布尔掩码快两个量级。

    输出 dict：列名 -> 形状 (T,) 的数组；另有 "n_hours" = T。
    逐小时网格从 EPOCH 开始、连续无缺，所以时刻 t 对应的下标 = floor((t - EPOCH) / 1 h)。
    """
    expected = pd.date_range(EPOCH, periods=len(hourly), freq="1h")
    assert hourly.index.equals(expected), "逐小时总表不是从 2001-01-01 起的连续网格，窗口下标会错位"
    arrays = {c: hourly[c].to_numpy(float) for c in hourly.columns}
    arrays["n_hours"] = len(hourly)
    return arrays


def window_index_range(t_decision):
    """决策时刻 t_d 之前的 24 h 窗口对应的下标范围 [first, last]（含两端）。

    只取"整个小时都在 t_d 之前"的小时戳：h + 1 h <= t_d。
    例：t_d = 12:30 -> 最后一个小时戳 11:00（覆盖 11:00-12:00），窗口为前一天 12:00 到当天 11:00，共 24 个。
        t_d = 12:00 -> 最后一个小时戳也是 11:00。
    """
    hours_since_epoch = (t_decision - EPOCH) / pd.Timedelta(hours=1)
    last = int(np.floor(hours_since_epoch - 1.0 + 1e-9))
    return last - W_PRE + 1, last


def window_features(arrays, t_decision):
    """一个到达前窗口的特征。

    输入
        arrays     : prepare_arrays 的输出
        t_decision : 决策时刻 t_d = t_a - tau（pandas.Timestamp，UTC）
    输出
        dict：各通道在窗口内的最大值（只用合格小时：台站数 >= 9 且条件数 <= COND_MAX），以及
              A0_drop   = -min(A0)，密度通道最大下降量 [%]
              A1_last   窗口内最后一个合格小时的 A1 [%]
              dst_min / dst_max  窗口内 Dst 的最小、最大值 [nT]
              n_valid   合格小时数
        窗口越界或合格小时不足 12 个时返回 None。
    """
    first, last = window_index_range(t_decision)
    if first < 0 or last >= arrays["n_hours"]:
        return None
    sl = slice(first, last + 1)
    good = arrays["valid"][sl] > 0.5
    if good.sum() < MIN_VALID_HOURS:
        return None
    features = {"n_valid": int(good.sum())}
    for channel in ("A1", "disp", "A1_legacy", "disp_raw"):
        features[channel] = float(np.nanmax(arrays[channel][sl][good]))
    for channel in ("A1_low", "disp_low"):
        v = arrays[channel][sl]
        features[channel] = float(np.nanmax(v)) if np.isfinite(v).sum() >= MIN_VALID_HOURS else np.nan
    features["A1_mean"] = float(np.nanmean(arrays["A1"][sl][good]))   # 窗口平均（敏感性检验：聚合方式换成平均）
    features["A0_drop"] = -float(np.nanmin(arrays["A0"][sl][good]))
    features["A1_last"] = float(arrays["A1"][sl][good][-1])      # 窗口内最后一个合格小时的 A1（"到达前最后一小时"取样）
    for channel in ("B", "V"):
        v = arrays[channel][sl]
        features[channel] = float(np.nanmax(v)) if np.isfinite(v).sum() >= MIN_VALID_HOURS else np.nan
    dst = arrays["Dst"][sl]
    if np.isfinite(dst).sum() < MIN_VALID_HOURS:
        return None
    features["dst_min"] = float(np.nanmin(dst))
    features["dst_max"] = float(np.nanmax(dst))
    return features


def is_isolated(t, all_times, days, exclude_self=True):
    """t 之前 days 天内有没有别的已编目扰动（激波或流界面）。

    输入
        t         : pandas.Timestamp
        all_times : 已排序的 numpy datetime64 数组
        days      : 往前看几天
    输出
        True = 之前 days 天内没有别的扰动
    例：all_times = [1 日, 5 日, 6 日]，t = 6 日，days = 3 -> 5 日在 3 天内 -> False
    """
    start = (t - pd.Timedelta(days=days)).to_datetime64()
    end = t.to_datetime64()
    if exclude_self:
        inside = (all_times >= start) & (all_times < end)
    else:
        inside = (all_times >= start) & (all_times <= end)
    return not inside.any()


def nothing_arrives(t_ref, all_times, clean_before_days):
    """参考时刻 t_ref 是否"什么都没有到达"：之前 clean_before_days 天到之后 72 h 内没有任何扰动。"""
    start = (t_ref - pd.Timedelta(days=clean_before_days)).to_datetime64()
    end = (t_ref + pd.Timedelta(hours=POST)).to_datetime64()
    return not ((all_times >= start) & (all_times <= end)).any()


def features_at_guards(arrays, t_arrival, guards, quiet_min_dst):
    """对一个到达（或参考）时刻，取每个守卫下的窗口特征；并检查宁静判据。

    输出
        dict 守卫 -> 特征字典；某个守卫的窗口不合格或不宁静时，该守卫的值为 None
    """
    out = {}
    for tau in guards:
        f = window_features(arrays, t_arrival - pd.Timedelta(hours=tau))
        if f is not None and quiet_min_dst is not None and not (f["dst_min"] > quiet_min_dst):
            f = None
        out[tau] = f
    return out


def build_pairs(arrays, positive_times, all_times, guards=GUARDS, isolation_days=None,
                clean_before_days=5, quiet_min_dst=QUIET_MIN_DST, fixed_across_guards=True,
                match_halfwidth_days=(90, 180, 365), n_negatives=4, seed=1):
    """构造配对的正负样本：每个正样本配 n_negatives 个时间上邻近的负样本。

    正样本：每个到达时刻 t_a 之前、留出守卫 tau 的 24 h 窗口。
    负样本：在 t_a 前后若干天内（整数天偏移，世界时相同）找参考时刻 t_ref，要求
            t_ref 之前 clean_before_days 天到之后 72 h 内没有任何已编目扰动，窗口同样合格、同样宁静。
    一个正样本配多个负样本，是为了压低"负样本恰好抽到谁"带来的随机波动；
    自助法重采样时，负样本跟着它所配的正样本一起进出。

    输入
        positive_times  : 到达时刻序列
        all_times       : 所有需要避开的扰动时刻（激波 + 流界面），已排序
        isolation_days  : 若给出，正样本还要求之前这么多天内没有别的扰动，负样本的
                          clean_before_days 也取同一个值（两类样本的"历史"对称）
        fixed_across_guards : True = 一个事件必须在所有守卫下都合格才保留（各守卫是同一批事件）
        match_halfwidth_days: 依次尝试的匹配半宽 [天]；None 表示不做时间匹配、在全时段均匀抽取
        n_negatives     : 每个正样本最多配几个负样本（至少配上 1 个才保留这个正样本）
        seed            : 随机种子
    输出
        pairs : DataFrame，每行一个 (事件, 守卫, 第 k 个负样本)，列：
                event_id, tau, k, t_pos, t_neg, match_days, 以及每个通道的 pos_<通道>、neg_<通道>
                （同一事件同一守卫的各行，pos_ 列相同）
        census: dict，记录每一步筛掉多少事件
    """
    rng = np.random.default_rng(seed)
    if isolation_days is not None:
        clean_before_days = isolation_days
    span_start = EPOCH + pd.Timedelta(days=clean_before_days + 2)
    span_end = EPOCH + pd.Timedelta(hours=arrays["n_hours"] - POST - 2)
    census = {"n_candidates": 0, "dropped_not_isolated": 0, "dropped_window_or_quiet": 0,
              "dropped_no_match": 0, "n_events": 0, "n_negatives_total": 0}
    rows = []
    for event_id, t_arrival in enumerate(positive_times):
        census["n_candidates"] += 1
        if isolation_days is not None and not is_isolated(t_arrival, all_times, isolation_days):
            census["dropped_not_isolated"] += 1
            continue
        pos = features_at_guards(arrays, t_arrival, guards, quiet_min_dst)
        valid_guards = [g for g in guards if pos[g] is not None]
        if (fixed_across_guards and len(valid_guards) < len(guards)) or not valid_guards:
            census["dropped_window_or_quiet"] += 1
            continue

        # ---- 找负样本参考时刻：先在窄的匹配半宽里找，找不够再放宽 ----
        found = []
        halfwidths = match_halfwidth_days if match_halfwidth_days is not None else (None,)
        for halfwidth in halfwidths:
            for _ in range(60 * n_negatives):
                if len(found) >= n_negatives:
                    break
                if halfwidth is None:      # 均匀抽取：全时段任意一天，世界时仍与正样本相同
                    total_days = int((span_end - span_start) / pd.Timedelta(days=1))
                    t_ref = (span_start.normalize() + pd.Timedelta(days=int(rng.integers(total_days)))
                             + (t_arrival - t_arrival.normalize()))
                else:
                    offset_days = int(rng.integers(-halfwidth, halfwidth + 1))
                    t_ref = t_arrival + pd.Timedelta(days=offset_days)
                if t_ref <= span_start or t_ref >= span_end:
                    continue
                if not nothing_arrives(t_ref, all_times, clean_before_days):
                    continue
                ref_day = (t_ref - EPOCH) / pd.Timedelta(days=1)
                # 同一个事件的几个负样本之间至少隔 1 天。不同事件可以共用同一个负样本窗口：
                # 若要求全局不重复，活跃年份里"干净"的日子很快被用完，排在后面的事件会配不上，
                # 样本就偏向了较早、较平静的年份。
                taken = np.array([f[3] for f in found])
                if len(taken) and np.min(np.abs(taken - ref_day)) < 1.0:
                    continue
                neg = features_at_guards(arrays, t_ref, guards, quiet_min_dst)
                if any(neg[g] is None for g in valid_guards):
                    continue
                found.append((t_ref, neg, abs((t_ref - t_arrival) / pd.Timedelta(days=1)), ref_day))
            if len(found) >= n_negatives:
                break
        if not found:
            census["dropped_no_match"] += 1
            continue
        census["n_events"] += 1
        census["n_negatives_total"] += len(found)
        for g in valid_guards:
            for k, (t_ref, neg, match_days, _) in enumerate(found):
                row = {"event_id": event_id, "tau": g, "k": k, "t_pos": t_arrival, "t_neg": t_ref,
                       "match_days": match_days}
                for key, value in pos[g].items():
                    row["pos_" + key] = value
                for key, value in neg[g].items():
                    row["neg_" + key] = value
                rows.append(row)
    return pd.DataFrame(rows), census


def pairs_to_matrices(part, channel):
    """把某一个守卫的配对表变成 (正样本向量, 负样本矩阵)。

    输入 part : build_pairs 输出里 tau 固定的那部分；channel : 通道名
    输出
        pos   : 形状 (n,)，每个事件一个值
        neg   : 形状 (n, K)，第 i 行是第 i 个事件所配的负样本，不足 K 个的位置为 NaN
        times : 形状 (n,)，各事件的到达时刻
    例：事件 A 配了 2 个负样本、事件 B 配了 1 个 -> neg = [[a1, a2], [b1, NaN]]
    """
    first = part[part["k"] == 0].sort_values("event_id")
    neg = part.pivot(index="event_id", columns="k", values="neg_" + channel).sort_index()
    assert (neg.index.to_numpy() == first["event_id"].to_numpy()).all()
    return first["pos_" + channel].to_numpy(float), neg.to_numpy(float), first["t_pos"]


def auc_from_scores(positive_scores, negative_scores):
    """ROC-AUC = 随机取一个正样本和一个负样本，正样本得分更高的概率（相等算一半）。

    用秩和公式：AUC = (R_pos - n_pos (n_pos + 1) / 2) / (n_pos n_neg)，R_pos 是正样本的秩之和。
    输入两个一维数组（NaN 自动去掉）；任一类为空时返回 NaN。
    例：正样本 [3, 4]，负样本 [1, 2] -> 1.0；正 [1, 4]，负 [2, 3] -> 0.5
    """
    positive_scores = np.ravel(positive_scores)      # ravel：把任意形状压平成一维
    negative_scores = np.ravel(negative_scores)      # 负样本可以是 (n, K) 的矩阵
    p = positive_scores[np.isfinite(positive_scores)]
    n = negative_scores[np.isfinite(negative_scores)]
    if len(p) == 0 or len(n) == 0:
        return np.nan
    ranks = stats.rankdata(np.r_[p, n])            # 平均秩，处理相等的值
    rank_sum_pos = ranks[:len(p)].sum()
    return float((rank_sum_pos - len(p) * (len(p) + 1) / 2.0) / (len(p) * len(n)))


def calendar_block_id(times):
    """把时刻换成 27 天日历块编号（从 2001-01-01 起数），所有样本共用同一套编号。

    输入 times : pandas 时间序列或 numpy datetime64 数组；输出整数数组。
    例：2001-01-10 -> 0；2001-01-30 -> 1
    """
    t = pd.DatetimeIndex(times)
    if t.tz is None:
        t = t.tz_localize("UTC")
    days = ((t - EPOCH) / pd.Timedelta(days=1)).to_numpy()
    return np.floor(days / BLOCK_D).astype(int)


def bootstrap_auc(groups, n_boot=2000, seed=0):
    """多组配对样本同步做 27 天块自助法，返回每个 (组, 通道) 的 AUC 点估计与自助分布。

    输入
        groups : dict 组名 -> {"block": 形状 (n,) 的日历块编号（每个事件一个，按正样本的到达时刻）,
                               "channels": {通道名: (pos (n,), neg (n,) 或 (n, K))}}
                 neg 的第 i 行是配给第 i 个正样本的负样本；重采样时正样本带着它的负样本一起抽取。
    输出
        point : dict (组名, 通道名) -> AUC
        boot  : dict (组名, 通道名) -> 形状 (n_boot,) 的数组
    同步的含义：每次重采样先在"所有组出现过的日历块"里有放回地抽一组块，所有组、所有通道都用这同一组块。
    所以任意两个量之差（通道之差、守卫之差、两类事件之差）的自助分布就是 boot[a] - boot[b]。
    例：块 [0, 1, 2] 抽到 [2, 2, 0] -> 第 2 块里的事件出现两次，第 1 块里的事件这一次不出现。
    """
    rng = np.random.default_rng(seed)
    all_blocks = np.unique(np.concatenate([np.asarray(g["block"]) for g in groups.values()]))
    position = {b: i for i, b in enumerate(all_blocks)}
    prepared = {}
    for name, g in groups.items():
        members = [[] for _ in all_blocks]
        for i, b in enumerate(np.asarray(g["block"])):
            members[position[b]].append(i)
        prepared[name] = ([np.asarray(m, int) for m in members],
                          {c: (np.asarray(p, float), np.asarray(n, float)) for c, (p, n) in g["channels"].items()})
    point, boot = {}, {}
    for name, (members, channels) in prepared.items():
        for c, (pos, neg) in channels.items():
            point[(name, c)] = auc_from_scores(pos, neg)
            boot[(name, c)] = np.full(n_boot, np.nan)
    for k in range(n_boot):
        drawn = rng.integers(len(all_blocks), size=len(all_blocks))      # 有放回地抽块
        for name, (members, channels) in prepared.items():
            picked = np.concatenate([members[d] for d in drawn])
            if len(picked) == 0:
                continue
            for c, (pos, neg) in channels.items():
                boot[(name, c)][k] = auc_from_scores(pos[picked], neg[picked])
    return point, boot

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

def score_pairs(pairs, series, hours=WINDOW_H):
    """给配对表的每一行补上各序列在决策时刻之前 hours 小时的平均（列名 pos_<名>、neg_<名>）。

    输入  pairs : build_pairs 的输出；series : dict 名 -> (T,) 数组
    """
    out = pairs[["event_id", "tau", "k", "t_pos", "t_neg"]].copy()
    cache = {}

    def scores_at(t_reference, tau):
        key = (t_reference, tau)
        if key not in cache:
            t_decision = t_reference - pd.Timedelta(hours=int(tau))
            cache[key] = {name: window_mean(values, t_decision, hours) for name, values in series.items()}
        return cache[key]

    for side, column in (("pos", "t_pos"), ("neg", "t_neg")):
        rows = [scores_at(t, tau) for t, tau in zip(out[column], out["tau"])]
        for name in series:
            out[f"{side}_{name}"] = [r[name] for r in rows]
    return out

def interval(values):
    """自助分布 -> [2.5 百分位, 97.5 百分位]。"""
    return [round(float(np.nanpercentile(values, 2.5)), 4), round(float(np.nanpercentile(values, 97.5)), 4)]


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


def effective_counts(part, name):
    """各守卫上真正有值的到达事件数与参照时刻数。输出 dict 守卫 -> {"n_pos", "n_neg"}。"""
    out = {}
    for tau in GUARDS:
        rows = part[part["tau"] == tau]
        out[str(tau)] = {"n_pos": int(np.isfinite(rows[rows["k"] == 0]["pos_" + name]).sum()), "n_neg": int(np.isfinite(rows["neg_" + name]).sum())}
    return out

def primary_test(scored, name="E_sun"):
    """主要假设：近段（守卫 0、3、6 h）平均 AUC 是否大于 0.5。

    输出 dict：value（点估计）、ci95（双侧）、lower_one_sided_5pct（自助分布第 5 百分位）、passed（第 5 百分位 > 0.5）、
              fraction_at_or_below_half（自助分布中 <= 0.5 的比例）、各守卫的有效事件数
    """
    point, boot = near_band_bootstrap(scored, [name], n_boot=N_BOOT)
    lower = float(np.nanpercentile(boot[name], 5))
    return {"value": round(point[name], 4), "ci95": interval(boot[name]), "lower_one_sided_5pct": round(lower, 4),
            "passed": bool(lower > 0.5), "fraction_at_or_below_half": round(float(np.mean(boot[name] <= 0.5)), 4),
            "effective_counts": effective_counts(scored, name)}
