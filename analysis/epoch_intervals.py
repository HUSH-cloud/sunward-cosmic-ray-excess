"""目录：从小时记录复算图 2 的六小时方向差及区间。
six_hour_values 对每个时刻取六小时均值，estimate_profile 作配对日历块重抽样。
运行 python3 epoch_intervals.py . build。产物 epoch_intervals.csv 在输出目录。
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
root = Path(sys.argv[1]).resolve()
output = Path(sys.argv[2])
output.mkdir(exist_ok=True, parents=True)
sys.path.insert(0, str(root / 'src/primary'))
import matched_event_analysis as analysis

def six_hour_values(values, times, start):
    """输入逐小时序列 (T,)、时刻 (N,) 和分箱起点小时。输出每个时刻的箱均值 (N,)，至少需要三个有效小时。"""
    hours = (pd.DatetimeIndex(times) - analysis.EPOCH) / pd.Timedelta(hours=1)
    first = np.floor(hours).astype(int) + start
    # 每行从分箱起点依次取 6 个小时，形状为 (N,6)。
    selected = values[first.to_numpy()[:, None] + np.arange(6)[None, :]]
    counts = np.isfinite(selected).sum(axis=1)
    return np.where(counts >= 3, np.nansum(selected, axis=1) / np.maximum(counts, 1), np.nan)

def estimate_profile(pairs, values):
    """输入一行一个配对的表和逐小时方向差 (T,)。输出各时间箱的均值、事件和参照数及逐点区间表。"""
    event_rows = pairs.drop_duplicates('event_id')
    block = analysis.calendar_block_id(event_rows.t_pos)
    blocks, membership = np.unique(block, return_inverse=True)
    # 抽中一个块时，同时带走该块内各事件的全部参照，保留原始的两组汇总均值定义。
    random = np.random.default_rng(20261213)
    multiplicity = random.multinomial(len(blocks), np.full(len(blocks), 1 / len(blocks)), size=2000)
    event_weights = multiplicity[:, membership]
    ref_weights = multiplicity[:, np.repeat(membership, 4)]
    assert np.array_equal(np.repeat(event_rows.event_id.to_numpy(), 4),pairs.event_id.to_numpy()), '参照与到达未对齐'
    output = []
    for start in range(-96,24,6):
        event = six_hour_values(values, event_rows.t_pos, start)
        reference = six_hour_values(values, pairs.t_neg, start)
        # @ 表示矩阵乘法，在每次重抽样中以出现次数加权得到组均值。
        event_means = (event_weights @ np.nan_to_num(event)) / (event_weights @ np.isfinite(event))
        ref_means = (ref_weights @ np.nan_to_num(reference)) / (ref_weights @ np.isfinite(reference))
        lower, upper = np.percentile(event_means - ref_means, [2.5,97.5])
        output.append(dict(bin_start=start, event_mean=np.nanmean(event),reference_mean=np.nanmean(reference),
                    difference=np.nanmean(event)-np.nanmean(reference),lower=lower,upper=upper,
                    n_events=np.isfinite(event).sum(),n_references=np.isfinite(reference).sum(),n_blocks=len(blocks)))
    return pd.DataFrame(output)

if __name__ == '__main__':
    # 第 1 步：按原规则先为全部到达匹配，再取 5 天隔离的 ICME 相关事件。
    data = root / 'data/primary'
    hourly = analysis.load_hourly(data)
    arrivals, _, times = analysis.load_disturbances(data)
    selected = arrivals.loc[(arrivals.time >= analysis.GMDN_START) & (arrivals.time < analysis.GMDN_END)]
    pairs, _ = analysis.build_pairs(analysis.prepare_arrays(hourly), list(selected.time), times, guards=analysis.SHORT_GUARDS, isolation_days=5,seed=1)
    pairs = pairs[(pairs.tau==0) & pairs.t_pos.isin(selected[selected.is_icme].time)].sort_values(['event_id','k'])
    assert len(pairs) == 560 and pairs.event_id.nunique() == 140, '请核查事件清单'
    # 第 2 步：从实测方向差复算均值和配对块区间，并逐箱核对旧数据。
    inputs = pd.read_parquet(data / 'muon_sunward_and_antisunward_contrasts_hourly.parquet').set_index('time')
    assert inputs.index.equals(hourly.index), '小时轴不一致'
    profile = estimate_profile(pairs, inputs.E_sun.to_numpy(float))
    old = pd.read_csv(root/'results/epoch_parts.csv').query("quantity=='E_sun'")
    errors = np.abs(profile.difference.to_numpy() - old.difference.to_numpy())
    print('最大绝对误差', errors.max(), profile.loc[profile.bin_start==-6].to_dict('records'))
    assert errors.max() < 1e-12, '方向差与原数据不符'
    profile.to_csv(output / ('epoch_intervals.csv'),index=False)
