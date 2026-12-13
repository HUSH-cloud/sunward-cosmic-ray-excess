"""目录：一小时空档的到达预报。训练只用早期记录，阈值只由决策时刻之前的分数确定。
prepare 构建训练和测试共同样本。past_alerts 按上一年分数给出阈值。evaluate 计算排序、事件覆盖率与区间。
运行 python analysis/rolling_alerts.py build/validation。输出 JSON、逐小时评分和逐事件记录。
"""
from pathlib import Path
import json
import os
import sys
import tempfile
import pandas as pd
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/secondary'))
from reproduce_secondary_analyses import stage_inputs

def prepare(work):
    """输入临时路径，返回特征表、列名、二元事件标签以及时间掩码，均按小时对齐。"""
    os.environ['NETWORK_CONFIG'] = 'clean_network'
    code, results = stage_inputs(ROOT/'data', work)
    sys.path.insert(0, str(code))
    import forecast_short_lead_events as study
    hourly = study.load_hourly()
    lead = 1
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
    features['rec27'] = study.recurrence_feature(dst, lead, 12)
    features['hours_since_arrival'], features['rec27_arrivals'] = study.arrival_history(n, arrivals, lead, 12)
    target = study.target_setup('icme_strict', n, lead, 12, features, dst, arrivals, is_icme, onsets)
    baseline = target['full']
    complete = np.isfinite(features[baseline + columns + study.MUON_CONE + study.CR_FEATURES]).all(axis=1).to_numpy()
    eligible = complete & target['risk'] & (hourly.index >= study.MUON_START) & (hourly.index < study.MUON_END)
    boundary = hourly.index.searchsorted(study.CALIBRATION_END)
    train = eligible & (np.arange(n) + lead + 12 + study.FOLLOW_H <= boundary)
    test = eligible & (np.arange(n) >= boundary)
    return features, baseline, columns, target, train, test
def past_alerts(probability, times):
    """输入概率与决策时刻 (n,)。输出每小时仅由前 365 天合格分数得到的阈值 (n,)。"""
    scores=pd.Series(probability,index=times)
    past=scores.rolling('365D',closed='left',min_periods=1).quantile(.8)
    assert pd.isna(past.iloc[0]),'首个小时不能用自己的分数定阈值'
    # 在测试期等距抽取几个时刻，直接与严格过去的历史分位数核对。
    for j in np.arange(1000,len(times),2500):
        before=(times<times[j]) & (times>=times[j]-pd.Timedelta(days=365))
        assert np.isclose(past.iloc[j],np.quantile(probability[before],.8)), '滚动阈值存在时间泄漏'
    return past.to_numpy()

def describe(values):
    """输入含原估计和抽样结果的向量，返回点估计和双侧 95% 区间。"""
    return {'value':float(values[0]),'ci95':np.quantile(values[1:],[.025,.975]).tolist()}

def evaluate(hours,events):
    """输入逐小时分数及目标到达小时。输出按 27 天块成对重抽的结果和事件表。"""
    from blockwise_forecast_intervals import block_draws,rank_probabilities
    times=hours.index
    blocks=((times-pd.Timestamp('2001-01-01',tz='UTC'))//pd.Timedelta(days=27)).to_numpy()
    index,weights=block_draws(blocks,2000,20261213)
    labels=hours.positive.to_numpy(bool)
    def totals(values):
        """输入与决策时间顺序一致的数组，返回各轮加权总量 (2001,)。"""
        return weights @ np.bincount(index,weights=values,minlength=weights.shape[1])
    counts=totals(np.ones(len(times)))
    windows=[]
    event_times=[]
    for arrival in events:
        left=times.searchsorted(arrival-pd.Timedelta(hours=12))
        right=times.searchsorted(arrival)
        if left<right:
            assert times[right-1]<arrival and times[left]>=arrival-pd.Timedelta(hours=12),'含到达当小时'
            windows.append(np.arange(left,right))
            event_times.append(arrival)
    audit=pd.DataFrame({'event_hour':event_times,'available_hours':[len(w) for w in windows]})
    event_index=[index[w[-1]] for w in windows]
    event_weights=weights[:,event_index]
    result={'n':len(hours),'positive':int(labels.sum()),'evaluable':len(windows)}
    metrics={}
    for name in ['baseline','muons','no_history','no_history_muons']:
        p=hours[name].to_numpy()
        alarm=p>=hours[name+'_threshold'].to_numpy()
        covered=np.array([alarm[window].any() for window in windows])
        audit[name]=covered.astype(int)
        alerts=totals(alarm)
        values={'auc':rank_probabilities(p,labels,index,weights),
                'brier':totals((p-labels)**2)/counts,
                'coverage':(event_weights @ covered)/event_weights.sum(axis=1),
                'duration':alerts/counts,'precision':totals(alarm & labels)/alerts}
        metrics[name]=values
        result[name]={k:describe(v) for k,v in values.items()}
        result[name].update(alert_hours=int(alarm.sum()),covered=int(covered.sum()),true_hours=int(sum(alarm & labels)))
    for left,right in [('muons','baseline'),('no_history_muons','no_history')]:
        result[left+'_gain']={key:describe(metrics[left][key]-metrics[right][key]) for key in metrics[left]}
    result['gained']=int(((audit.muons==1)&(audit.baseline==0)).sum())
    result['lost']=int(((audit.muons==0)&(audit.baseline==1)).sum())
    return result,audit

def run(work,output):
    """输入独立工作目录和输出目录。拟合固定模型，2017 年只积累评分，2018–2025 年计分。"""
    table,base,muons,target,train,test=prepare(work)
    import forecast_short_lead_events as study
    scores=pd.DataFrame(index=table.index[test])
    scores['positive']=target['y'][test]
    reduced=[key for key in base if key not in study.ARRIVAL_FEATURES]
    assert (len(base),len(reduced),len(muons))==(25,23,10),'特征数量与方法不一致'
    for name,columns in [('baseline',base),('muons',base+muons),('no_history',reduced),('no_history_muons',reduced+muons)]:
        values=table[columns].to_numpy(float)
        _,probability=study.fit_scores('logistic',values,target['y'],train,test)
        scores[name]=probability
        scores[name+'_threshold']=past_alerts(probability,scores.index)
    check=scores.loc['2018':'2025'].copy()
    assert check.notna().all().all(), '检验期评分或阈值有缺失'
    events=table.index[target['events']]
    result,event_table=evaluate(check,events)
    result.update(training_hours=int(train.sum()),warmup_hours=len(scores)-len(check))
    scores.to_csv(output/'rolling_scores.csv',float_format='%.10g')
    event_table.to_csv(output/'rolling_events.csv',index=False)
    (output/'rolling_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    output = Path(sys.argv[1])
    output.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as workspace:
        run(Path(workspace),output)
