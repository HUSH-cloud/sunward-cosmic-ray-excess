"""目录：使用同一套逐小时特征复核朝日方向差的预报增量。
prepare 生成特征、标签和训练检验掩码；run 按特征组合比较逻辑回归并输出配对区间。
运行 python3 arrival_ablation.py . build。结果保存在输出目录的 arrival_ablation.json。
"""
from pathlib import Path
import json
import os
import sys
import tempfile
import pandas as pd
import numpy as np


ROOT = Path(sys.argv[1]).resolve()
output = Path(sys.argv[2])
output.mkdir(exist_ok=True, parents=True)
sys.path.insert(0, str(ROOT / 'src/secondary'))
from reproduce_secondary_analyses import stage_inputs

def prepare(work):
    """输入临时路径，返回特征表、列名、二元事件标签以及时间掩码，均按小时对齐。"""
    os.environ['NETWORK_CONFIG'] = 'clean_network'
    code, results = stage_inputs(ROOT/'data', work)
    sys.path.insert(0, str(code))
    import forecast_short_lead_events as study
    hourly = study.load_hourly()
    n = len(hourly)
    dst = hourly['Dst'].to_numpy(float)
    onsets = study.storm_onsets(dst)['onset'].to_numpy()
    catalog, _, _ = study.load_disturbances()
    hour = np.floor((catalog.time - study.EPOCH) / pd.Timedelta(hours=1)).astype(int)
    arrivals = np.unique(hour)
    is_icme = np.array([catalog.loc[hour == h, 'is_icme'].any() for h in arrivals])
    field = pd.read_parquet(work/'data/proc/omni_imf_hourly.parquet')
    selected = list(json.loads((results/'sunward_muon_contrast_results.json').read_text())['candidates'])
    particles, columns = study.muon_feature_table(hourly, selected)
    features = study.feature_table(hourly, field, onsets).join(particles)
    features['rec27'] = study.recurrence_feature(dst, 0, 12)
    features['hours_since_arrival'], features['rec27_arrivals'] = study.arrival_history(n, arrivals, 0, 12)
    target = study.target_setup('icme_strict', n, 0, 12, features, dst, arrivals, is_icme, onsets)
    baseline = target['full']
    complete = np.isfinite(features[baseline + columns + study.MUON_CONE + study.CR_FEATURES]).all(axis=1).to_numpy()
    eligible = complete & target['risk'] & (hourly.index >= study.MUON_START) & (hourly.index < study.MUON_END)
    boundary = hourly.index.searchsorted(study.CALIBRATION_END)
    train = eligible & (np.arange(n) + 12 + study.FOLLOW_H <= boundary)
    test = eligible & (np.arange(n) >= boundary)
    assert train.sum() == 85196 and test.sum() == 63713, '与主稿的共同小时数不符'
    return features, baseline, columns, target, train, test

def run(work):
    """输入临时目录。拟合四组逻辑回归，按 27 天时间块做 1000 次配对重抽样。"""
    features, baseline, muons, target, train, test = prepare(work)
    import forecast_short_lead_events as study
    from blockwise_forecast_intervals import forecast_intervals
    y = target['y']

    # 第 1 步：只加朝日、仅加其余四个量、或五个量全加。所有模型使用相同样本。
    sun = [column for column in muons if 'E_sun' in column]
    others = [column for column in muons if column not in sun]
    assert len(sun)==2 and len(others)==8, '特征定义不符'
    models = {}
    for name, extra in [('base',[]), ('sun',sun),('others',others),('all',muons)]:
        values = features[baseline + extra].to_numpy(float)
        models[name] = study.fit_scores('logistic', values, y, train, test)
    # 第 2 步：为每次到达收集所有覆盖它的合格决策时刻。
    ids = np.flatnonzero(test)
    position = {hour:i for i,hour in enumerate(ids)}
    strict = []
    windows = []
    for hour in target['events']:
        if hour in position:
            strict.append(position[hour])
        eligible = [position[t] for t in range(hour-11,hour+1) if t in position]
        if eligible:
            windows.append(np.array(eligible))
    assert len(windows)==119 and len(strict)==104, '事件时刻匹配异常'
    pairs = [('sun','base'),('all','others'),('others','base'),('all','base'),('all','sun')]
    # 第 3 步：同一日历块上配对，比较逐小时区分度和事件获警比例。
    block = np.floor((features.index[test]-study.EPOCH)/pd.Timedelta(days=27)).to_numpy(int)
    report = forecast_intervals(models, y[test], block, np.array(strict), windows, pairs, 1000)

    assert report['auc']['all']['value']==0.7266 and report['auc']['base']['value']==0.6802, '基准与主分析不符'
    report['window_events'] = len(windows)
    # 逐小时阳性比例以告警小时为分母。按事件计数时，每次到达只计一次。
    report['operating_point'] = {}
    for name, (scores, probabilities) in models.items():
        alarm = scores >= np.quantile(scores, 0.80)
        hit_hours = int(y[test][alarm].sum())
        warned_before_hour = 0
        for hour in target['events']:
            earlier = [position[t] for t in range(hour-11, hour) if t in position]
            if earlier and alarm[earlier].any():
                warned_before_hour += 1
        report['operating_point'][name] = dict(alarm_hours=int(alarm.sum()),
            positive_alarm_hours=hit_hours, precision=float(hit_hours/alarm.sum()),
            warned_before_arrival_hour=warned_before_hour)
    report['covered'] = {key: round(val['value']*len(windows)) for key, val in report['hit_window'].items()}
    (output / "arrival_ablation.json").write_text(json.dumps(report, indent=2))

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as folder:
        run(Path(folder))
