"""目录：读取 Oliveira 实测激波目录、匹配事件、将时标提前及估计 AUC 和事件内胜率。
reproduce_primary_results.py 调用本模块；程序产物见该入口。read_spacecraft_shocks 核对源文件校验和；
match_event_clocks 要求 ±3 小时内双向唯一匹配；make_score_arrays 保证每个完整小时都结束于零点之前或恰好当时。
pooled_metrics、paired_metrics 和 block_intervals 分别给总体秩比较、事件内比较及 27 日块 95% 区间。
"""
from hashlib import md5

import numpy as np
import pandas as pd

GUARDS_HOURS = (0, 3, 6, 96, 120, 144)
CALENDAR_ORIGIN = pd.Timestamp('2001-01-01', tz='UTC')
CATALOG_END = pd.Timestamp('2025-01-01', tz='UTC')
RESAMPLES = 2000


def read_spacecraft_shocks(path):
    """输入 Zenodo 原表路径；输出 650 行的激波编号及上游卫星时刻，均按 UTC 解释。"""
    assert md5(path.read_bytes()).hexdigest() == 'e1bd2f0925a3a97b2ccaaf7f2c85379b', '与冻结的 Zenodo 数据版本不一致。'
    columns = ['shock_id', 'year', 'month', 'day', 'spacecraft_hhmm']
    table = pd.read_csv(path, sep=r'\s+', comment='#', header=None, usecols=range(5), names=columns)
    assert len(table) == 650 and table.shock_id.is_unique, '原表事件数或编号与记录不符。'
    # 例如 0058 表示当天 00:58；原表用整数读入时自动丢失前导零。
    hhmm = table.spacecraft_hhmm
    assert hhmm.mod(100).between(0, 59).all() and hhmm.floordiv(100).between(0, 23).all(), '目录时刻不合法。'
    dates = pd.to_datetime(table[['year', 'month', 'day']], utc=True)
    table['spacecraft_shock_utc'] = dates + pd.to_timedelta(hhmm.floordiv(100) * 60 + hhmm.mod(100), unit='min')
    return table[['shock_id', 'spacecraft_shock_utc']]


def match_event_clocks(pairs, shocks):
    """输入原配对表和实测激波表；输出每个唯一事件的时间匹配状态、外部编号、时差及较早零点。"""
    events = pairs[['event_id', 'arrival_utc']].drop_duplicates().sort_values('arrival_utc').copy()
    assert events.event_id.is_unique, '同一事件编号出现多个时刻。'
    matches = {}
    max_separation = pd.Timedelta(hours=3)
    for event in events.itertuples():
        if event.arrival_utc < CATALOG_END:
            candidates = shocks.loc[(shocks.spacecraft_shock_utc - event.arrival_utc).abs().le(max_separation)]
            matches[event.event_id] = candidates.shock_id.tolist()
    usage = pd.Series([number for candidates in matches.values() for number in candidates], dtype=int).value_counts()
    clocks = shocks.set_index('shock_id').spacecraft_shock_utc
    rows = []
    for event in events.itertuples():
        row = {'event_id': event.event_id, 'arrival_utc': event.arrival_utc, 'association': 'outside_coverage',
               'shock_id': None, 'spacecraft_shock_utc': pd.NaT, 'earlier_clock_utc': pd.NaT,
               'spacecraft_minus_original_minutes': np.nan}
        if event.event_id in matches:
            candidates = matches[event.event_id]
            row['association'] = 'unmatched' if not candidates else 'ambiguous'
            if len(candidates) == 1 and usage[candidates[0]] == 1:
                shock_time = clocks.loc[candidates[0]]
                row.update(association='unique', shock_id=candidates[0], spacecraft_shock_utc=shock_time,
                           earlier_clock_utc=min(shock_time, event.arrival_utc),
                           spacecraft_minus_original_minutes=(shock_time - event.arrival_utc) / pd.Timedelta(minutes=1))
        rows.append(row)
    result = pd.DataFrame(rows)
    result['shock_id'] = result.shock_id.astype('Int64')
    return result


def make_score_arrays(pairs, hourly, event_shift):
    """输入配对时刻、E_sun 小时序列和各事件的时间平移；输出正分数 (6,n)、负分数 (6,n,k)、块号 (n,) 和得分明细。"""
    # 第一步：rolling(6) 是连续六行的滑动平均；shift(1) 让 12:00 读取 06:00--11:00 的整小时。
    window_ending = hourly.rolling(window=6, min_periods=4).mean().shift(1)
    pairs = pairs.sort_values(['event_id', 'reference_id']).copy()
    shift = pairs.event_id.map(event_shift)
    assert shift.notna().all(), '匹配样本缺少时标平移。'
    event_clock = pairs.arrival_utc + shift
    reference_clock = pairs.reference_utc + shift
    event_ids = np.sort(pairs.event_id.unique())
    original_clock = pairs.drop_duplicates('event_id').arrival_utc
    block_ids = ((original_clock - CALENDAR_ORIGIN) // pd.Timedelta(days=27)).to_numpy()
    n_controls = pairs.reference_id.max() + 1
    positive = np.full((len(GUARDS_HOURS), len(event_ids)), np.nan)
    negative = np.full((len(GUARDS_HOURS), len(event_ids), n_controls), np.nan)
    rows = []
    for index, guard in enumerate(GUARDS_HOURS):
        # 第二步：floor('h') 向下取整保证实际使用的小时结束于较早时钟减保护间隔之前或当时。
        event_end = (event_clock - pd.Timedelta(hours=guard)).dt.floor('h')
        control_end = (reference_clock - pd.Timedelta(hours=guard)).dt.floor('h')
        part = pairs[['event_id', 'reference_id']].copy()
        part['guard_hours'] = guard
        part['event_window_end_utc'] = event_end
        part['reference_window_end_utc'] = control_end
        part['event_contrast_percent'] = window_ending.reindex(event_end).to_numpy()
        part['reference_contrast_percent'] = window_ending.reindex(control_end).to_numpy()
        positive[index] = part.drop_duplicates('event_id').event_contrast_percent.to_numpy()
        negative[index] = part.pivot(index='event_id', columns='reference_id', values='reference_contrast_percent').reindex(index=event_ids, columns=range(n_controls)).to_numpy()
        rows.append(part)
    return positive, negative, block_ids, pd.concat(rows, ignore_index=True)


def pooled_metrics(positive, negative):
    """输入 (6,n)、(6,n,k) 分数数组；输出 6 个 AUC，之后附近段、远段和近减远统计量。平局记半分。"""
    values = []
    for event_scores, reference_scores in zip(positive, negative):
        controls = np.sort(reference_scores[np.isfinite(reference_scores)])
        events = event_scores[np.isfinite(event_scores)]
        if not len(controls) or not len(events):
            values.append(np.nan)
            continue
        # searchsorted 左右边界的平均给相同数值的比较半分，与 Mann--Whitney 秩和一致。
        below = np.searchsorted(controls, events, side='left')
        below_or_tied = np.searchsorted(controls, events, side='right')
        values.append((below + below_or_tied).mean() / (2 * len(controls)))
    near, far = np.mean(values[:3]), np.mean(values[3:])
    return np.array([*values, near, far, near - far])


def paired_metrics(positive, negative):
    """输入 (6,n)、(6,n,k) 分数；输出完整的 (6,m) 事件内平均胜率和 (n,k) 同一参照全六段有效掩码。"""
    # 第一步：同一事件的同一参照在所有六个间隔均有可用数据，避免近远样本发生替换。
    complete = np.all(np.isfinite(positive[:, :, None]) & np.isfinite(negative), axis=0)
    comparisons = (positive[:, :, None] > negative).astype(float) + 0.5 * (positive[:, :, None] == negative)
    # 第二步：先为每个事件平均其参照，每个事件最终等权。
    usable_events = complete.any(axis=1)
    paired = np.where(complete[None, :, :], comparisons, 0).sum(axis=2)[:, usable_events]
    return paired / complete.sum(axis=1)[usable_events], complete


def summarize_paired(scores):
    """输入 (6,m) 事件内胜率；输出依次为六个间隔均值、近段、远段及近减远。"""
    values = scores.mean(axis=1)
    near, far = values[:3].mean(), values[3:].mean()
    return np.array([*values, near, far, near - far])


def block_intervals(block_ids, statistic):
    """输入 (n,) 原到达的 27 日块及接收行下标的统计函数；输出点值和双侧 95% 百分位区间等。"""
    blocks = np.unique(block_ids)
    assert len(blocks) >= 1, '无可用时间块。'
    members = [np.flatnonzero(block_ids == block) for block in blocks]
    point = statistic(np.arange(len(block_ids)))
    rng = np.random.default_rng(0)
    draws = []
    enough_blocks = len(blocks) >= 5 and len(block_ids) >= 10
    if enough_blocks:
        for _ in range(RESAMPLES):
            sample_blocks = rng.integers(len(blocks), size=len(blocks))
            rows = np.concatenate([members[block] for block in sample_blocks])
            draws.append(statistic(rows))
        intervals = np.nanpercentile(draws, (2.5, 97.5), axis=0).T
    labels = [f'guard_{g}h' for g in GUARDS_HOURS] + ['near', 'far', 'near_minus_far']
    estimates = {}
    for index, label in enumerate(labels):
        estimates[label] = {'value': float(point[index]), 'ci95': intervals[index].tolist() if enough_blocks else None}
    return {'n_events': len(block_ids), 'n_blocks': len(blocks), 'metrics': estimates}

