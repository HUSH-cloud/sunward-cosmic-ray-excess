"""
analysis_core.py —— 台网、事件配对与统计共用的函数
======================================================================

这个文件做什么
--------------
各检验共用以下样本构造与统计方法。
  第 1 部分  台站处理：去趋势异常、各站对"各向同性下降"的相对响应 kappa_s、逐小时台网拟合
  第 2 部分  读入逐小时总表与事件目录
  第 3 部分  窗口与样本：到达前窗口的特征、正样本、时间匹配的负样本
  第 4 部分  统计：ROC-AUC、同步的 27 天块自助法、偏秩相关

统计与质控约定
--------------
  (1) NMDB 和 OMNI 的小时戳 h 表示 [h, h+1 h) 的平均；只用 h+1 h 不晚于决策时刻 t_a - tau 的小时。
  (2) 台网拟合使用标定期密度响应 kappa_s：a'_s = kappa_s*A0 + c_s*(Ac cos phi_s + As sin phi_s)。
  (3) 局地异常 a_s = 100*(r_s/b_s - 1)，单位为百分数。
  (4) 构造宁静风险集时，正负样本使用相同的最低 Dst 阈值。
  (5) 每小时要求至少九站、拟合条件数至多六；权重为标定期宁静小时所估噪声方差的倒数。
  (6) 排除残差超过本站噪声五倍的台站后重拟合，每小时至多剔除两站。
  (7) 按相同日历块同步重抽各时距和通道，保留差值统计量的配对结构。

提供的函数（每个一句话）
------------------------
calibrate_viewing_directions(...)        由宁静期日变化标定各站观测方向与耦合尺度（全球台网用）
detrend_anomalies(rates)                 30 天尾随 q80 基线 + 27 天同世界时日变，返回 a'_s(t) [%]
estimate_density_response(...)           各站对各向同性下降的相对响应 kappa_s（极区站约为 1）
estimate_station_noise(...)              各站宁静期噪声 sigma_s，用作拟合权重
fit_network(...)                         逐小时台网拟合，返回 A0、A1、离散度等
load_hourly()                            逐小时总表（各向异性 + OMNI）
load_disturbances()                      激波表与 CIR 流界面表
prepare_arrays(hourly)                   把总表转成 numpy 数组字典，加快取窗口
window_features(arrays, t_decision)      一个 24 h 窗口的各通道特征
is_isolated(t, all_times, days)          t 之前 days 天内有没有别的扰动
build_pairs(...)                         构造配对的正负样本（每个正样本配若干负样本，可要求跨守卫固定）
pairs_to_matrices(part, channel)         配对表 -> (正样本向量, 负样本矩阵)
auc_from_scores(pos, neg)                ROC-AUC（秩和公式）
calendar_block_id(times)                 把时刻换成 27 天日历块编号
bootstrap_auc(groups, ...)               多组配对样本同步重采样，返回每个 (组, 通道) 的 AUC 自助分布
summarize(point, boot)                   点估计 + 95% 区间
partial_spearman(x, y, controls)         偏斯皮尔曼秩相关
bootstrap_statistic(...)                 任意事件级统计量的块自助法分布

在工作包根目录运行
------------------
    python src/secondary/reproduce_secondary_analyses.py --data data --output 重算结果 --analysis all

产物
----
本文件不写任何结果文件，只提供函数。

符号与单位（与论文一致）
------------------------
r_s(t)   台站 s 的归一化计数率，无量纲，约为 1
a'_s(t)  去趋势异常 [%]，负值 = 计数低于局地基线
A0       密度通道（各向同性部分，按极区站的响应定标）[%]
A1       一阶谐波幅度 [%]
disp     扣除 kappa_s*A0 之后的跨台站离散度 sigma [%]
tau      到达前守卫 [h]；决策时刻 t_d = t_a - tau
Dst [nT] 负值 = 磁暴；B [nT]；V [km/s]
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

import json as _json

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SRC_DIR)

# ---------------------------------------------------------------- 配置
# 入口建立以下临时工作目录，并检查 17 站清单。
PROC_DIR = os.path.join(ROOT_DIR, "data", "proc_clean_network")
RESULTS_DIR = os.path.join(ROOT_DIR, "results_clean_network")

POLAR_REFERENCE = ["THUL", "INVK", "APTY", "OULU"]      # 截止刚度 < 1 GV，定义 kappa = 1 的参考
MIDLAT_REFERENCE = ["NEWK", "LMKS", "ROME", "ATHN", "MOSC", "JUNG1"]
# 本文台站使用的垂直地磁截止刚度 [GV]。低、高刚度分组使用下方数值。
CUTOFF_GV = {"THUL": 0.00, "INVK": 0.30, "APTY": 0.65, "OULU": 0.81,
             "NEWK": 2.40, "LMKS": 3.84, "ROME": 6.27, "ATHN": 8.53,
             "SOPO": 0.10, "KERG": 1.14, "MOSC": 2.43, "JUNG1": 4.50,
             "AATB": 6.69, "FSMT": 0.30, "MXCO": 8.20, "NAIN": 0.30, "PWNK": 0.30}


def _network():
    """由临时工作区的台网筛选记录读取台站表和用于逐站敏感性的台站表。"""
    with open(os.path.join(RESULTS_DIR, "network.json"), encoding="utf-8") as handle:
        network = _json.load(handle)
    assert set(network["stations"]) == set(CUTOFF_GV), "台站与稿件的 17 站清单不匹配。"
    return network["stations"], network["core"]


STATIONS, CORE = _network()
LOW_CUTOFF = [s for s in STATIONS if CUTOFF_GV[s] <= 2.5]   # 暴时截止刚度效应可忽略的台站

CALIBRATION_END = pd.Timestamp("2017-01-01", tz="UTC")   # 所有标定常数只用这之前的数据
W_PRE = 24            # [h] 到达前窗口长度
POST = 72             # [h] 到达后考察时长
NSTA_MIN = 9          # 每小时拟合至少 9 个台站才使用
COND_MAX = 6.0        # 拟合的条件数上限。有因纽维克（唯一朝西的站）时条件数约 3.5-3.8，
                      # 没有它时约 8.3-8.6、A1 的宁静噪声几乎翻倍；取 6 把这两种情况分开
MIN_VALID_HOURS = 12  # 窗口内至少 12 个合格小时
BLOCK_D = 27          # [天] 自助法块长 = 一个太阳自转周
QUIET_MIN_DST = -50.0  # [nT] 宁静判据：窗口内 Dst 最小值必须高于它
GUARDS = (0, 6, 12, 24, 36, 48, 72)                       # [h] 论文里报告的守卫
EPOCH = pd.Timestamp("2001-01-01", tz="UTC")              # 逐小时网格的起点


# ======================================================================
# 第 1 部分：台站处理
# ======================================================================
def detrend_anomalies(rates):
    """各台站的去趋势异常 a'_s(t)，全部只用过去的数据。

    输入
        rates : DataFrame，行 = 逐小时 UTC，列 = 台站，值为归一化计数率 r_s(t)
    输出
        DataFrame，形状同输入，单位 %。
    步骤
        b_s(t)  = r_s 在 [t-30 天, t) 内的 80 百分位（尾随，shift(1) 保证不含当前小时）
        a_s(t)  = 100 * (r_s / b_s - 1)                       相对当时基线的百分数
        D_s(t)  = a_s 在前 27 天同一世界时的平均（尾随）       长期存在的日变波
        a'_s(t) = a_s - D_s
    """
    baseline = rates.shift(1).rolling(24 * 30, min_periods=24 * 10).quantile(0.8)
    anomaly = 100.0 * (rates / baseline - 1.0)
    diurnal = pd.DataFrame(index=anomaly.index, columns=anomaly.columns, dtype=float)
    for station in anomaly.columns:
        series = anomaly[station]
        # 按世界时的钟点分组；组内每个元素是"同一钟点、相隔 1 天"的序列，
        # shift(1) 后取 27 个值的滑动平均 = 前 27 天同一钟点的平均
        diurnal[station] = series.groupby(series.index.hour, group_keys=False).apply(
            lambda g: g.shift(1).rolling(27, min_periods=9).mean())
    return anomaly - diurnal


def calibrate_viewing_directions(rates, dst, gle_dates, time_to=None, time_from=None):
    """从宁静期的太阳日变化标定各站的有效渐近经度与一阶谐波耦合尺度。

    物理：共转各向异性在日地坐标系里方向固定（地方时约 18 h）。一个台站在哪个世界时记录到
    日变极大，就说明它那时正"看着"18 h 方向，由此得到它实际观测的经度（含地磁偏转）。

    输入
        rates     : DataFrame，逐小时 r_s(t)
        dst       : Series，逐小时 Dst [nT]
        gle_dates : 地面增强事件的日期列表（前后各 1 天不用）
        time_from, time_to : 只用这段时间；默认到标定期结束
    输出
        dict 台站 -> {"amp_pct": 日变幅度 d_s [%], "ut_max": 极大值所在世界时 [h], "r2": 拟合优度,
                      "lambda_asy_degE": 有效渐近经度 [度，(-180, 180]], "coupling_scale": c_s}
        c_s = d_s / （中纬度参考站 d_s 的中位数）。数据不足的台站幅度为 NaN。
    做法（与旧脚本 wp1b 相同）
        x_s(t) = r_s(t) - 之前 24 h 的平均；在宁静小时（Dst > -30 nT、非 GLE 日）按世界时求平均得 24 点剖面；
        对剖面拟合 const + a cos(2 pi h/24) + b sin(2 pi h/24)，幅度 = sqrt(a^2+b^2)，极大值时刻 = atan2(b, a)。
    """
    time_to = CALIBRATION_END if time_to is None else time_to
    gle_days = set()
    for d in pd.to_datetime(list(gle_dates)):
        for k in (-1, 0, 1):
            gle_days.add((d + pd.Timedelta(days=k)).date())
    is_gle = np.array([t.date() in gle_days for t in rates.index])
    quiet = (np.asarray(dst.reindex(rates.index)) > -30.0) & ~is_gle & np.asarray(rates.index < time_to)
    if time_from is not None:
        quiet &= np.asarray(rates.index >= time_from)
    hours = np.arange(24)
    out = {}
    for station in rates.columns:
        x = rates[station] - rates[station].rolling(24, min_periods=18).mean().shift(1)
        segment = x[quiet]
        profile = (segment.groupby(segment.index.hour).mean().reindex(range(24)).to_numpy()) * 100.0
        counts = segment.groupby(segment.index.hour).count().reindex(range(24)).fillna(0).to_numpy()
        ok = np.isfinite(profile) & (counts >= 200)             # 每个钟点至少 200 个宁静小时
        if ok.sum() < 20:
            out[station] = {"amp_pct": np.nan, "ut_max": np.nan, "r2": np.nan, "lambda_asy_degE": np.nan}
            continue
        design = np.column_stack([np.ones(ok.sum()), np.cos(2 * np.pi * hours[ok] / 24), np.sin(2 * np.pi * hours[ok] / 24)])
        beta, *_ = np.linalg.lstsq(design, profile[ok], rcond=None)
        amplitude = float(np.hypot(beta[1], beta[2]))
        ut_max = float((np.arctan2(beta[2], beta[1]) * 24 / (2 * np.pi)) % 24)
        fitted = design @ beta
        total = np.sum((profile[ok] - profile[ok].mean()) ** 2)
        r2 = float(1 - np.sum((profile[ok] - fitted) ** 2) / total) if total > 0 else np.nan
        out[station] = {"amp_pct": amplitude, "ut_max": ut_max, "r2": r2,
                        "lambda_asy_degE": float((15 * (18 - ut_max) + 180) % 360 - 180)}
    reference = np.nanmedian([out[s]["amp_pct"] for s in MIDLAT_REFERENCE if s in out])
    for station in out:
        out[station]["coupling_scale"] = out[station]["amp_pct"] / reference
    return out


def estimate_density_response(anomalies, dst, time_from=None, time_to=CALIBRATION_END,
                              reference_depth=-1.5):
    """各站对"各向同性下降"的相对响应 kappa_s。

    物理：一次福布什下降在截止刚度高的台站更浅（刚度谱约为 R^-1）。以四个极区站的平均异常
    ref(t) 为参考，在"正处于福布什下降中"的小时上，把每个站的异常对 ref 做过原点的回归，
    斜率就是 kappa_s。极区站按定义约为 1，罗马、雅典预期约 0.5-0.7。

    输入
        anomalies : detrend_anomalies 的输出
        dst       : Series，逐小时 Dst [nT]，索引与 anomalies 对齐
        time_from, time_to : 只用这段时间（默认到标定期结束）
        reference_depth    : ref <= 这个值 [%] 才算"处于下降中"
    输出
        kappa : dict 台站 -> 斜率；n_hours : 用到的小时数
    只用 Dst > -50 nT 的小时，避免磁暴主相的截止刚度变化混进来。
    """
    reference = anomalies[POLAR_REFERENCE].mean(axis=1, skipna=False)   # 四站都有数据才算
    use = (reference <= reference_depth) & (dst.reindex(anomalies.index) > -50.0)
    use &= anomalies.index < time_to
    if time_from is not None:
        use &= anomalies.index >= time_from
    ref = reference[use]
    kappa = {}
    for station in anomalies.columns:
        a = anomalies.loc[use, station]
        ok = a.notna()
        if ok.sum() < 200:
            kappa[station] = np.nan
            continue
        kappa[station] = float((a[ok] * ref[ok]).sum() / (ref[ok] ** 2).sum())
    return kappa, int(use.sum())


def estimate_station_noise(anomalies, kappa, dst, time_to=CALIBRATION_END):
    """各站宁静期的噪声水平 sigma_s [%]，用作拟合的权重（只用标定期）。

    做法：先用等权的"只含密度项"拟合得到 A0d(t) = sum(kappa*a') / sum(kappa^2)，
          各站残差 dev_s = a'_s - kappa_s * A0d；
          sigma_s = 1.4826 * 宁静小时（Dst > -30 nT）里 |dev_s - 中位数| 的中位数。
    1.4826 * MAD 是对标准差的稳健估计：对高斯噪声它等于标准差，但不受少数大跳变（效率台阶）的影响。

    输入
        anomalies : DataFrame，a'_s(t)
        kappa     : dict 台站 -> kappa_s
        dst       : Series，逐小时 Dst
    输出
        dict 台站 -> sigma_s
    """
    stations = list(anomalies.columns)
    k = np.array([kappa[st] for st in stations])
    values = anomalies.to_numpy(float)
    ok = np.isfinite(values)
    weight_sum = np.where(ok, k * k, 0.0).sum(axis=1)
    density = np.where(weight_sum > 0, np.nansum(values * k, axis=1) / np.where(weight_sum > 0, weight_sum, 1.0), np.nan)
    deviation = values - k[None, :] * density[:, None]
    use = (np.asarray(dst.reindex(anomalies.index)) > -30.0) & np.asarray(anomalies.index < time_to) & (ok.sum(axis=1) >= 5)
    noise = {}
    for j, st in enumerate(stations):
        d = deviation[use, j]
        d = d[np.isfinite(d)]
        noise[st] = float(1.4826 * np.median(np.abs(d - np.median(d))))
    return noise


def fit_network(anomalies, stations, lambda_asy, coupling, kappa, sigma=None, rows=None, min_stations=5,
                reject_sigma=5.0, max_reject=2):
    """逐小时台网拟合（论文 台网谐波模型），按各站噪声加权的最小二乘。

        a'_s(t) = kappa_s * A0(t) + c_s * [ Ac(t) cos phi_s(t) + As(t) sin phi_s(t) ] + 残差
        phi_s(t) = 2*pi*( UT_h + lambda_asy_s / 15 ) / 24
        使 sum_s (残差_s / sigma_s)^2 最小

    输入
        anomalies  : DataFrame，逐小时 a'_s
        stations   : 参与拟合的台站名列表，长度 S
        lambda_asy : 形状 (S,)，各站有效渐近经度 [度，东经为正]
        coupling   : 形状 (S,)，一阶谐波耦合尺度 c_s
        kappa      : 形状 (S,)，密度响应 kappa_s；全部填 1 就是旧版的形式
        sigma      : 形状 (S,)，各站噪声 sigma_s [%]；None = 等权（旧版）
        rows       : 可选布尔数组 (T,)，只拟合这些小时（省时间）
        reject_sigma : 稳健处理的门限。拟合后若某站的残差超过它自身噪声的 reject_sigma 倍，
                       剔除残差最大的那个站再拟合一次，最多剔除 max_reject 个站。None = 不剔除。
                       用途：单个台站持续几小时的效率台阶，去尖峰抓不住，会让 A1 凭空出现百分之几到十几。
                       一阶谐波形式的真实各向异性会被拟合吸收，不会被当成离群；
                       5 倍噪声约为 2%，比文献里损失锥亏损的典型幅度（约 1%）大，所以也不会剔掉真实的窄亏损。
    输出
        DataFrame（索引同 anomalies），列：
          A0, Ac, As, A1       拟合系数与 A1 = sqrt(Ac^2 + As^2) [%]
          n_sta                该小时参与拟合的台站数（剔除离群站之后）
          disp                 扣掉 kappa_s*A0d 之后的加权离散度 [%]：
                               sqrt( sum (残差/sigma)^2 / (n-1) ) * sigma_ref，
                               sigma_ref 取各站 sigma 的中位数，使单位仍是 %。不含任何方向信息。
          disp_raw             a'_s 本身的跨站标准差 [%]（旧版的离散度，等权、不扣密度）
          cond                 加权设计矩阵的条件数（观测方向挤在一起时变大，拟合不可靠）
    加权的做法：把设计矩阵的每一行和观测值都除以该站的 sigma，再做普通最小二乘。
    """
    lambda_asy = np.asarray(lambda_asy, float)
    coupling = np.asarray(coupling, float)
    kappa = np.asarray(kappa, float)
    sigma = np.ones(len(stations)) if sigma is None else np.asarray(sigma, float)
    sigma_ref = float(np.median(sigma))
    values = anomalies[stations].to_numpy(float)                 # 形状 (T, S)
    n_hours = values.shape[0]
    ut_hour = anomalies.index.hour.to_numpy()
    phase_offset = 2 * np.pi * (lambda_asy / 15.0) / 24.0        # 各站相位偏置
    hour_angle = 2 * np.pi * np.arange(24) / 24.0
    cos_table = np.cos(hour_angle[:, None] + phase_offset[None, :])   # 形状 (24, S)
    sin_table = np.sin(hour_angle[:, None] + phase_offset[None, :])

    out = np.full((n_hours, 8), np.nan)
    which = np.arange(n_hours) if rows is None else np.where(rows)[0]
    for i in which:
        a = values[i]
        ok = np.isfinite(a)
        n = int(ok.sum())
        if n < min_stations:
            continue
        h = ut_hour[i]
        raw_spread = np.std(a[ok], ddof=1)                    # 旧版离散度：剔除离群站之前、等权
        for attempt in range(max_reject + 1):
            n = int(ok.sum())
            k, w = kappa[ok], 1.0 / sigma[ok]
            design = np.column_stack([k, coupling[ok] * cos_table[h, ok],
                                      coupling[ok] * sin_table[h, ok]])   # 形状 (n, 3)
            beta, *_ = np.linalg.lstsq(design * w[:, None], a[ok] * w, rcond=None)   # 加权最小二乘
            scaled = (a[ok] - design @ beta) * w              # 各站残差 / 各站噪声
            worst = int(np.argmax(np.abs(scaled)))
            if (reject_sigma is None or attempt == max_reject or abs(scaled[worst]) <= reject_sigma
                    or n - 1 < min_stations):
                break
            ok[np.where(ok)[0][worst]] = False                # 剔除残差最大的那个站，再拟合一次
        density_only = float((k * a[ok] * w * w).sum() / (k * k * w * w).sum())  # 只拟合 kappa*A0 的加权解
        scaled_residual = (a[ok] - k * density_only) * w
        out[i] = (beta[0], beta[1], beta[2], np.hypot(beta[1], beta[2]), n,
                  np.sqrt((scaled_residual ** 2).sum() / (n - 1)) * sigma_ref, raw_spread,
                  np.linalg.cond(design * w[:, None]))      # 条件数：越大，三个参数越难同时定准
    return pd.DataFrame(out, index=anomalies.index,
                        columns=["A0", "Ac", "As", "A1", "n_sta", "disp", "disp_raw", "cond"])


# ======================================================================
# 第 2 部分：读数据
# ======================================================================
def load_hourly():
    """逐小时总表：台网各向异性 + OMNI。

    输出 DataFrame，索引为逐小时 UTC（小时戳 h 表示 [h, h+1h) 的平均），主要列：
        A0, A1, disp, n_sta             加权台网拟合（含 kappa）
        A1_legacy, disp_raw             旧版拟合（kappa = 1）与旧版离散度，用于对比
        A1_low, disp_low, n_low         只用低截止刚度台站的拟合
        Dst, B, V, Bz, Pdyn, F107       OMNI
        valid                           1 = 合格小时（台站数 >= 9 且条件数 <= COND_MAX），0 = 不合格
    """
    aniso = pd.read_parquet(os.path.join(PROC_DIR, "neutron_monitor_anisotropy_hourly.parquet")).set_index("time")
    aniso.index = pd.DatetimeIndex(aniso.index)
    omni = pd.read_parquet(os.path.join(PROC_DIR, "omni_hourly_2001_2026.parquet")).set_index("time")
    omni.index = pd.DatetimeIndex(omni.index)
    keep = [c for c in ["Dst", "B", "V", "Bz", "Pdyn", "F107", "n", "R_sunspot"] if c in omni.columns]   # n = 质子数密度
    hourly = aniso.join(omni[keep], how="left")
    # 合格小时：至少 9 个台站参与拟合，且拟合的条件数不超过 COND_MAX（即朝西的方向有台站在看）
    hourly["valid"] = ((hourly["n_sta"] >= NSTA_MIN) & (hourly["cond"] <= COND_MAX)).astype(float)
    return hourly


def load_disturbances():
    """读入激波表与 CIR 流界面表。

    输出
        shocks     : DataFrame，列 time（到达时刻，UTC）、source、is_icme（Richardson-Cane 表里有对应 ICME）
        interfaces : DataFrame，列 time（流界面时刻）
        all_times  : numpy datetime64 数组，两者合并后排序，用来判断"附近有没有扰动"
    """
    shocks = pd.read_csv(os.path.join(PROC_DIR, "merged_interplanetary_disturbance_arrivals.csv"))
    shocks["time"] = pd.to_datetime(shocks["time"], utc=True)
    shocks = shocks.sort_values("time").reset_index(drop=True)
    shocks["is_icme"] = shocks["rc_icme_start"].notna()
    interfaces = pd.read_csv(os.path.join(PROC_DIR, "stream_interfaces.csv"))
    interfaces["time"] = pd.to_datetime(interfaces["time"], utc=True)
    interfaces = interfaces.sort_values("time").reset_index(drop=True)
    all_times = np.sort(np.r_[shocks["time"].values, interfaces["time"].values])
    return shocks, interfaces, all_times


# ======================================================================
# 第 3 部分：窗口与样本
# ======================================================================
WINDOW_CHANNELS = ("A1", "disp", "A1_legacy", "disp_raw", "A1_low", "disp_low", "B", "V")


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


# ======================================================================
# 第 4 部分：统计
# ======================================================================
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


def summarize(point, boot_values):
    """点估计 + 95% 区间（2.5 与 97.5 百分位）。输出 {"value": .., "ci95": [.., ..]}。"""
    finite = boot_values[np.isfinite(boot_values)]
    lower, upper = np.percentile(finite, [2.5, 97.5])
    return {"value": round(float(point), 4), "ci95": [round(float(lower), 4), round(float(upper), 4)]}


def partial_spearman(x, y, controls=None):
    """偏斯皮尔曼相关：把所有变量换成秩，从 x 和 y 的秩里回归掉控制变量的秩，再求残差的相关。

    输入 x, y : 形状 (n,)；controls : 列表，每个形状 (n,)，None = 不加控制
    输出 (rho, n)；有效样本少于 20 个时 rho = NaN
    """
    columns = [x, y] + ([] if controls is None else list(controls))
    data = np.column_stack(columns)
    ok = np.isfinite(data).all(axis=1)
    if ok.sum() < 20:
        return np.nan, int(ok.sum())
    ranks = np.column_stack([stats.rankdata(data[ok, j]) for j in range(data.shape[1])])
    rx, ry = ranks[:, 0], ranks[:, 1]
    if ranks.shape[1] > 2:
        design = np.column_stack([np.ones(len(rx)), ranks[:, 2:]])
        rx = rx - design @ np.linalg.lstsq(design, rx, rcond=None)[0]     # @ 是矩阵乘法
        ry = ry - design @ np.linalg.lstsq(design, ry, rcond=None)[0]
    return float(np.corrcoef(rx, ry)[0, 1]), int(ok.sum())


def bootstrap_statistic(statistic, block_ids, n_boot=2000, seed=0):
    """任意事件级统计量的 27 天块自助法。

    输入
        statistic : 函数，输入一组事件下标（形状 (m,)），输出一个数
        block_ids : 形状 (n,)，每个事件的日历块编号
    输出
        形状 (n_boot,) 的数组
    """
    rng = np.random.default_rng(seed)
    unique_blocks = np.unique(block_ids)
    members = [np.where(block_ids == b)[0] for b in unique_blocks]
    values = np.full(n_boot, np.nan)
    for k in range(n_boot):
        drawn = rng.integers(len(unique_blocks), size=len(unique_blocks))
        values[k] = statistic(np.concatenate([members[d] for d in drawn]))
    return values


# ======================================================================
# 自检：玩具例子
# ======================================================================
if __name__ == "__main__":
    assert auc_from_scores(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert auc_from_scores(np.array([1.0, 4.0]), np.array([2.0, 3.0])) == 0.5
    first, last = window_index_range(pd.Timestamp("2001-01-02 12:30", tz="UTC"))
    assert EPOCH + pd.Timedelta(hours=last) == pd.Timestamp("2001-01-02 11:00", tz="UTC"), "最后一小时应为 11:00"
    assert last - first + 1 == 24
    first2, last2 = window_index_range(pd.Timestamp("2001-01-02 12:00", tz="UTC"))
    assert last2 == last, "整点决策时刻：最后一个完整小时仍是 11:00"
    rho, n = partial_spearman(np.arange(30.0), np.arange(30.0) ** 2)
    assert abs(rho - 1.0) < 1e-12
    print("analysis_core 自检通过")
