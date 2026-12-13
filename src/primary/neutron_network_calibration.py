"""目录：中子台站的去尖峰、方向标定、去趋势、噪声和逐小时加权拟合。
network_coherent_despike 用各站同时偏离的程度区分单站尖峰和空间天气变化。
calibrate_viewing_directions 利用宁静期太阳日变；detrend_anomalies 用过去时段移除基线和日波。
estimate_density_response、estimate_station_noise 估计每站的密度及噪声响应；fit_network 给出逐小时谐波、台站数和条件数。
本模块由 rebuild_neutron_network.py 调用，输入输出见每个函数。
"""
import numpy as np
import pandas as pd

POLAR_REFERENCE = ["THUL", "INVK", "APTY", "OULU"]      # 截止刚度 < 1 GV，定义 kappa = 1 的参考
MIDLAT_REFERENCE = ["NEWK", "LMKS", "ROME", "ATHN", "MOSC", "JUNG1", "KIEL2"]   # 耦合尺度 c_s 的归一化参考
# 垂直地磁截止刚度 R_c [GV]。前 13 个来自论文表 1（Smart & Shea 2009）；
# 其余为 NMDB 台站信息页上的数值（用于复现原定标与刚度分组）。
CUTOFF_GV = {"THUL": 0.00, "INVK": 0.30, "APTY": 0.65, "OULU": 0.81, "NEWK": 2.40,
             "LMKS": 3.84, "ROME": 6.27, "ATHN": 8.53, "SOPO": 0.10, "KERG": 1.14,
             "MOSC": 2.43, "JUNG1": 4.50, "KIEL2": 2.36,
             "FSMT": 0.30, "PWNK": 0.30, "NAIN": 0.30, "CALG": 1.08, "MXCO": 8.20, "MCMU": 0.30,   # MXCO：NMDB 台站页 8.2 GV（2026-11-29 核对；旧值 8.28）
             "TERA": 0.01, "MWSN": 0.22, "SNAE": 0.73, "MRNY": 0.03, "TXBY": 0.48, "YKTK": 1.65,
             "MGDN": 2.10, "IRKT": 3.64, "IRK2": 3.64, "NVBK": 2.91, "NRLK": 0.63, "AATB": 6.69,
             "HRMS": 4.58, "PTFM": 6.98, "TSMB": 9.15, "BKSN": 5.60, "DRBS": 3.18, "KIEL": 2.36,
             "JUNG": 4.49, "CALM": 6.95, "ESOI": 10.75, "PSNM": 16.80, "NANM": 7.10, "ARNM": 7.10,
             "DOMC": 0.01, "JBGO": 0.30, "TIBT": 14.10}



CALIBRATION_END = pd.Timestamp("2017-01-01", tz="UTC")
DESPIKE_WINDOW_H = 25        # 去尖峰用的尾随窗口 [h]
DESPIKE_N_MAD = 5.0          # 偏离超过 5 倍 MAD 判为尖峰
COMMON_TOLERANCE = 0.5       # 允许台站与台网公共偏离相差 50%（各站对同一次下降的响应幅度不同）
def network_coherent_despike(rates):
    """去尖峰：只删"这个台站自己跳、别的台站没跳"的小时。

    输入
        rates : DataFrame，逐小时 r_s(t)，列 = 台站
    输出
        cleaned : 同形状，尖峰处为 NaN
        removed : 同形状的布尔表，True = 该小时被判为尖峰

    做法（全部只用当前及过去的数据）
        dev_s(t)  = r_s(t) - r_s 在最近 25 h 的中位数            台站相对自己近期水平的偏离
        MAD_s(t)  = |dev_s| 在最近 25 h 的中位数                 台站自己的噪声水平
        common(t) = 各台站 dev_s(t) 的中位数（至少 4 站）         台网公共的偏离（福布什下降在这里）
        判为尖峰： |dev_s - common| > 5 * MAD_s + 0.5 * |common|
        另外，长缺口之后算不出近期中位数的头几个小时也不采用（见函数末尾的说明）。
    最后一项的含义：同一次下降在不同截止刚度的台站幅度可以差几成，所以允许偏离公共值的一半。
    例：某小时所有台站都比近期低 4%，common = -4%，没有台站被删；
        只有一个台站低 4%、其余不变，common = 0，这个台站被删。
    """
    running_median = rates.rolling(DESPIKE_WINDOW_H, min_periods=5).median()
    deviation = rates - running_median
    mad = deviation.abs().rolling(DESPIKE_WINDOW_H, min_periods=5).median()
    # 防止"自我掩护"：台站出故障时会连着出一串坏值，把它自己最近 25 h 的 MAD 撑大，后面的坏值就判不出来了
    # （例：2026-05-26/27 因纽维克连续十几个小时在 75%-96% 之间乱跳）。
    # 做法：MAD 不允许超过它自己过去 30 天典型值的 2 倍（过去 30 天的中位数，只用过去的数据）。
    typical_mad = mad.shift(1).rolling(24 * 30, min_periods=24 * 5).median()
    mad = mad.where(~(mad > 2.0 * typical_mad), 2.0 * typical_mad)
    enough = deviation.notna().sum(axis=1) >= 4
    common = deviation.median(axis=1).where(enough, 0.0)
    excess = deviation.sub(common, axis=0).abs()          # sub(..., axis=0)：每一行减去该行的公共值
    tolerance = DESPIKE_N_MAD * (mad + 1e-4)
    tolerance = tolerance.add(COMMON_TOLERANCE * common.abs(), axis=0)
    removed = (excess > tolerance) & rates.notna()
    # 断测恢复后的"观察期"：长时间缺测之后，最近 25 h 里有效值不足 5 个，算不出近期中位数，
    # 这个小时就无从判断是否正常，先不采用。实际效果是长缺口之后的头 4 个小时被丢弃。
    # 原因：台站恢复运行的第一个小时往往是不完整的（例：2025-05-07 14 UT 因纽维克恢复时读数低了 20%），
    # 而因纽维克在拟合里杠杆最大，这一个值就能造出 15% 的假各向异性。
    unverified = running_median.isna() & rates.notna()
    removed = removed | unverified
    return rates.where(~removed), removed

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
    具体计算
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
    """逐小时台网拟合，按各站噪声加权的最小二乘。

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
