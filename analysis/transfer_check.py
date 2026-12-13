"""目录：冻结预报模型，分开核查 2026 年缪子数据可用性和中子台网跨时段表现。

运行 python analysis/transfer_check.py build/forecast，输出参数、可用性、逐时预测、事件及汇总。
freeze 保存训练均值、尺度和回归系数。predict 只用固定数值评分。score_period 核对事件与时钟。
check_noon 比较前六小时和同一世界时的中子方向差。run 区分两种仪器的样本和结论。
"""
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
import rolling_alerts

ROOT = Path(__file__).resolve().parents[1]
BEGIN = pd.Timestamp('2026-01-01', tz='UTC')
END = pd.Timestamp('2026-07-01', tz='UTC')
HOUR = pd.Timedelta(hours=1)

def freeze(table, names, labels, train):
    """输入 (T,P) 特征表、变量名、(T,) 标签和训练掩码。返回可移植的回归参数字典。"""
    values = table[names].to_numpy(float)[train]
    assert np.isfinite(values).all(), '原始训练行的新增预测量有缺失'
    center = values.mean(axis=0)
    scale = values.std(axis=0) + 1e-12
    model = LogisticRegression(max_iter=3000).fit((values-center)/scale, labels[train])
    return dict(names=names, center=center.tolist(), scale=scale.tolist(),
                coefficients=model.coef_[0].tolist(), intercept=float(model.intercept_[0]))

def predict(table, params):
    """输入 (T,P) 表和保存的参数。返回 (T,) 概率，@ 将各列按系数加权求和。"""
    values = table[params['names']].to_numpy(float)
    standard = (values - params['center']) / params['scale']
    return expit(standard @ np.array(params['coefficients']) + params['intercept'])

def interval(values):
    """输入原统计量和重抽值 (2001,)，输出估计、逐点区间与可用抽样数。"""
    usable = values[1:][np.isfinite(values[1:])]
    return dict(value=float(values[0]), ci95=np.quantile(usable,[.025,.975]).tolist(), draws=len(usable))

def score_period(frame, target, events, models, destination, name, begin=BEGIN, end=END):
    """输入合格行、标签、到达时刻、已冻结参数、目录和可选的半年边界。返回半年评估结果并写逐时和逐事件表。"""
    from blockwise_forecast_intervals import block_draws, rank_probabilities
    scores = pd.DataFrame(index=frame.index)
    scores['positive'] = target.loc[frame.index]
    for key,params in models.items():
        scores[key] = predict(frame,params)
        scores[key+'_threshold'] = rolling_alerts.past_alerts(scores[key].to_numpy(),scores.index)
    # 决策和目标窗均在上半年内。例如 6 月 30 日 11 时发报，最后目标小时是 23 时。
    test = scores.loc[(scores.index >= begin) & (scores.index+12*HOUR < end)].copy()
    assert test.notna().all().all() and len(test)>0, '半年内没有共同可用数据或阈值缺失'
    event_table = pd.DataFrame(index=events)
    count = []
    for arrival in events:
        count.append(int(((test.index >= arrival-12*HOUR) & (test.index < arrival)).sum()))
    event_table['opportunities'] = count
    labels = test.positive.to_numpy(bool)
    assert 0 < labels.sum() < len(test), '必须同时有阳性和阴性小时'
    block = ((test.index-pd.Timestamp('2001-01-01',tz='UTC'))//pd.Timedelta(days=27)).to_numpy()
    inverse, weights = block_draws(block,2000,20261213)
    output = dict(hours=len(test),positive_hours=int(labels.sum()),blocks=int(weights.shape[1]),
                  catalog_events=len(events),evaluable_events=sum(n>0 for n in count))
    areas,errors = {},{}
    for key in models:
        prob = test[key].to_numpy()
        test[key+'_alert'] = test[key] >= test[key+'_threshold']
        alert = test[key+'_alert']
        flags = []
        for arrival in events:
            window = (test.index >= arrival-12*HOUR) & (test.index < arrival)
            flags.append(int(alert.loc[window].any()) if window.any() else None)
        event_table[key] = flags
        areas[key] = rank_probabilities(prob,labels,inverse,weights)
        errors[key] = (weights @ np.bincount(inverse,weights=(prob-labels)**2))/(weights @ np.bincount(inverse))
        output[key] = dict(auc=interval(areas[key]),brier=interval(errors[key]),covered=int(event_table[key].sum()),
                           alert_hours=int(alert.sum()),true_hours=int((alert & labels).sum()))
    other = list(models)[1]
    output['change'] = dict(auc=interval(areas[other]-areas['baseline']),
                            brier=interval(errors[other]-errors['baseline']))
    test.to_csv(destination/(name+'_scores.csv'),float_format='%.12g',index_label='time')
    event_table.to_csv(destination/(name+'_events.csv'),index_label='event_hour')
    return output

def check_noon(noon,events,disturbances,destination):
    """输入按小时的 A12、半年到达时刻、所有扰动时刻和目录。输出每次到达配对差与分块均值。"""
    from geometry_validation import mean_check
    average = noon.loc[(noon.index>=BEGIN)&(noon.index<END)].rolling(6,min_periods=4).mean().shift(1)
    pairs = []
    for arrival in events:
        score = average.get(arrival,np.nan)
        for week in [-4,-3,-2,-1,1,2,3,4]:
            ref = arrival + pd.Timedelta(days=7*week)
            if ((disturbances>=ref-pd.Timedelta(days=5)) & (disturbances<=ref+pd.Timedelta(days=3))).any():
                continue
            value = average.get(ref,np.nan)
            if np.isfinite(value) and np.isfinite(score):
                pairs.append([arrival,ref,score,value,score-value])
    table = pd.DataFrame(pairs,columns=['arrival_hour','reference_hour','event','reference','change'])
    table.to_csv(destination/'noon_pairs.csv',index=False)
    return mean_check(table.groupby('arrival_hour').change.mean())

def run(work,destination):
    """输入空工作目录与输出目录。冻结参数，验证历史回放并执行中子台网对照。"""
    # 第 1 步。原模型拟合行不变，既有测试行与公开评分逐行核对。
    table,base,muons,target,train,test = rolling_alerts.prepare(work)
    import forecast_short_lead_events as study
    hourly = study.load_hourly()
    noon = hourly.A_c12.where(hourly.valid==1)
    assert np.allclose(noon.dropna(),-hourly.Ac.loc[noon.dropna().index]), 'A12 的符号不一致'
    for length in [6,12]:
        table[f'noon_{length}'] = study.past(noon,length,'mean')
    sets = {'baseline':base,'muons':base+muons,'neutron':base+['noon_6','noon_12']}
    labels = pd.Series(target['y'],index=table.index)
    assert train.sum()==85196 and table.index[train].max()+85*HOUR<=study.CALIBRATION_END, '训练截止不一致'
    model = {key:freeze(table,columns,target['y'],train) for key,columns in sets.items()}
    reference = pd.read_csv(ROOT/'results/validation/rolling_scores.csv',parse_dates=['time']).set_index('time')
    assert reference.index.equals(table.index[test]), '已发表的样本时间有变化'
    for key in ['baseline','muons']:
        probability = predict(table.loc[test],model[key])
        assert np.max(np.abs(reference[key]-probability)) < 1e-9, '没有重现冻结前的分数'
    metadata = dict(training_end=str(table.index[train].max()),training_hours=int(train.sum()),buffer_hours=72,
                    lead_hours=[1,12],history_days=365,threshold_quantile=.80,models=model)
    (destination/'frozen_models.json').write_text(json.dumps(metadata,indent=2,allow_nan=False)+'\n')

    # 第 2 步。只统计目标时段内实测值，不能把 2025 年底的尾随均值当作 2026 年观测。
    section = (table.index>=BEGIN)&(table.index<END)
    record = pd.read_parquet(ROOT/'data/primary/muon_sunward_and_antisunward_contrasts_hourly.parquet').set_index('time')
    vector = pd.read_parquet(ROOT/'data/secondary/muon_anisotropy_and_field_aligned_contrasts_hourly.parquet').set_index('time')
    hours_sector = int(record.E_sun.loc[section].count())
    hours_dipole = int(vector.xi_x.loc[section].count())
    assert hours_sector==hours_dipole==0, '归档中的缪子覆盖已变化，请执行独立回放'
    events = table.index[target['events']]
    events = events[(events>=BEGIN)&(events<END)]
    full = pd.date_range(BEGIN,END,freq='h',inclusive='left')
    assert len(events)==17 and table.index[section].equals(full), '半年网格或目录版本已变化'
    check = dict(begin=str(BEGIN),end_exclusive=str(END),hours=len(full),valid_muon_sector=hours_sector,
                 valid_muon_dipole=hours_dipole,valid_noon=int(noon.loc[section].count()),
                 muon_evaluation='unavailable',catalog_hours=[str(t) for t in events])
    (destination/'coverage_2026.json').write_text(json.dumps(check,indent=2)+'\n')

    # 第 3 步。中子网络独立列出，不能补填原模型的缪子通道。
    valid = np.isfinite(table[sets['neutron']]).all(axis=1) & target['risk'] & (table.index>=study.CALIBRATION_END)
    transfer = score_period(table.loc[valid],labels,events,{k:model[k] for k in ['baseline','neutron']},
                            destination,'neutron')
    catalog,interfaces,_ = study.load_disturbances()
    disturbances = pd.DatetimeIndex(pd.concat([catalog.time,interfaces.time]))
    transfer['noon_pairs'] = check_noon(noon,events,disturbances,destination)
    (destination/'neutron_summary.json').write_text(json.dumps(transfer,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory() as workspace:
        run(Path(workspace),args.output)

