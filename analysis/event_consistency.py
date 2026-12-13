"""目录：从已配对的事件和小时表计算图 3 的逐事件方向差，检查覆盖门槛。
paired_values 按同一事件的有效参照求均值，main 写逐事件表和三个覆盖条件的统计量。
先运行主分析，再在仓库根目录运行 python analysis/event_consistency.py . build。
"""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

def paired_values(series, pairs, minimum):
    """输入连续的方向差序列 (T,)、事件与参照表 (560,4)、小时门槛。返回每个事件一行的表。"""
    # shift(1) 使到达所在小时不进入之前的六小时窗口。
    window = series.rolling(6, min_periods=minimum).mean().shift(1)
    sample = pairs.copy()
    for source, destination in [('arrival_utc','event'), ('reference_utc','reference')]:
        end = sample[source].dt.floor('h')
        sample[destination] = window.reindex(end).to_numpy()
    events = sample.groupby('event_id').agg(
        time=('arrival_utc','first'), event=('event','first'),
        n_references=('reference','count'), reference=('reference','mean'))
    events['difference'] = events.event - events.reference
    return events.dropna(subset=['difference'])

def main(root, output):
    """输入仓库根路径、主分析输出路径。保存图中样本和敏感性结果，不返回数组。"""
    pairs = pd.read_csv(output/'gmdn_five_day_icme_reference_pairs.csv',
                        parse_dates=['arrival_utc','reference_utc'])
    path = root/'data/primary/muon_sunward_and_antisunward_contrasts_hourly.parquet'
    hourly = pd.read_parquet(path).set_index('time').E_sun
    summary = {}
    for minimum in (3,4,6):
        sample = paired_values(hourly,pairs,minimum)
        if minimum == 3:
            assert len(sample)==140 and sample.n_references.sum()==549, '与叠加历元末箱不符'
            sample.to_csv(output/'paired_contrasts.csv')
        earlier = sample.time.dt.year <= 2016
        entry = {}
        for label,part in [('all',sample),('2006-2016',sample[earlier]),('2017-2025',sample[~earlier])]:
            entry[label] = dict(n=len(part), positive=int((part.difference>0).sum()),
                                median=float(part.difference.median()),mean=float(part.difference.mean()))
        summary[str(minimum)] = entry
    (output/'event_consistency.json').write_text(json.dumps(summary,indent=2)+'\n')

if __name__ == '__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
