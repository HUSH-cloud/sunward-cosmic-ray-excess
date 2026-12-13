"""目录：复核到达提前量、告警启动、虚警负担和概率校准。

运行 python analysis/alert_evaluation.py build/forecast
从 results/validation 读取已发布的两模型分数及 111 次可评估事件。输出逐事件、阈值、校准表。
read_sample 核对目标。opportunities 记录每个提前量是否可观测。lead_profile 统计逐事件覆盖。
threshold_checks 核算时长和虚警。fit_calibration 拟合截距与斜率。calibration 逐年验证并分箱。
"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src/secondary'))
from blockwise_forecast_intervals import block_draws
DATA=ROOT/'results/validation'
MODELS=['baseline','muons']
LEADS=np.arange(1,13)
HOUR=pd.Timedelta(hours=1)

def read_sample():
    """返回 2017 起的分数、2018–2025 样本、111 个到达小时及 27 日块索引与配对权重。"""
    scores=pd.read_csv(DATA/'rolling_scores.csv',parse_dates=['time']).set_index('time')
    events=pd.read_csv(DATA/'rolling_events.csv',parse_dates=['event_hour']).set_index('event_hour')
    test=scores.loc['2018':'2025']
    assert test.index.is_monotonic_increasing and test.index.is_unique, '时钟需唯一且递增'
    assert len(test)==56781 and len(events)==111, '样本已改变'
    upcoming=np.zeros(len(test),bool)
    for arrival in events.index:
        upcoming |= (test.index>=arrival-12*HOUR) & (test.index<arrival)
    assert np.array_equal(upcoming,test.positive.to_numpy()), '目标窗或目录到达时刻不一致'
    blocks=((test.index-pd.Timestamp('2001-01-01',tz='UTC'))//pd.Timedelta(days=27)).to_numpy()
    index,weights=block_draws(blocks,2000,20261213)
    return scores,test,events,index,weights

def opportunities(test,events):
    """输入测试小时和到达事件，返回事件×提前小时索引 (111,12) 和能否识别新告警的小时掩码。"""
    # 第 1 列是到达前一小时，第 12 列为到达前十二小时。-1 表示该小时没有决策。
    times=events.index.repeat(12)-pd.to_timedelta(np.tile(LEADS,len(events)),unit='h')
    positions=test.index.get_indexer(times).reshape(len(events),12)
    assert np.array_equal((positions>=0).sum(axis=1),events.available_hours), '逐事件小时数不一致'
    adjacent=test.index.to_series().diff().eq(HOUR)
    return positions,adjacent

def longest(positions,allowed):
    """输入 (事件,12) 整数位置与 (小时,) 判据。返回最早满足条件的提前量，0 表示没有。"""
    valid=(positions>=0) & np.asarray(allowed)[np.maximum(positions,0)]
    return (valid*LEADS).max(axis=1)

def bounds(draws):
    """输入含原统计量的配对重抽数组 (2001,)，返回其余 2000 个值的分位数。"""
    assert np.isfinite(draws).all(), '存在无定义的重抽估计'
    return np.quantile(draws[1:],[.025,.975])

def lead_profile(leads,positions,index,weights,quantile,kind):
    """输入每事件最早告警和可用提前量、块权重和告警定义，输出 12 行覆盖率及配对区间。"""
    # 每个事件只计一次。与原文相同，事件归入最后一个合格决策的时间块。
    by_event=weights[:,index[positions.max(axis=1)]]
    rows=[]
    curves=[]
    for minimum in LEADS:
        valid=leads[kind+'_possible'].to_numpy()>=minimum
        first=leads[kind+'_baseline'].to_numpy()>=minimum
        second=leads[kind+'_muons'].to_numpy()>=minimum
        assert not ((first|second)&~valid).any(), '覆盖事件必须有可观测的决策小时'
        gains=second.astype(float)-first.astype(float)
        change=(by_event@gains)/(by_event@valid.astype(float))
        curves.append(change)
        lower,upper=bounds(change)
        rows.append(dict(percentile=quantile,kind=kind,minimum_hours=minimum,events=int(valid.sum()),
                         baseline=int(first.sum()),muons=int(second.sum()),added=int((second & ~first).sum()),
                         lost=int((first & ~second).sum()),change=change[0],lower=lower,upper=upper))
    return rows,curves

def simultaneous(rows,curves):
    """输入相同块抽样下的 96 行估计和每行 2001 个数。加入最大标准化偏差的同时区间。"""
    matrix=np.asarray(curves)
    assert matrix.shape==(96,2001), '必须包含四个阈值、两种定义和十二个提前量'
    center=matrix[:,0]
    spread=matrix[:,1:].std(axis=1,ddof=1)
    assert (spread>0).all(), '退化的提前量无法标准化'
    # 每次抽样在 96 种比较中保留最大绝对标准化偏差，再取 95% 分位数。
    deviation=np.abs((matrix[:,1:]-center[:,None])/spread[:,None])
    critical=np.quantile(deviation.max(axis=0),.95)
    for row,estimate,error in zip(rows,center,spread):
        row.update(simultaneous_low=estimate-critical*error,simultaneous_high=estimate+critical*error)

def hourly_average(values,index,weights,include=None):
    """输入 (T,) 小时值、日历块和抽样权重，可选有效掩码。返回 (2001,) 均值。"""
    if include is None:
        include=np.ones(len(index),bool)
    size=weights.shape[1]
    counts=np.bincount(index[include],minlength=size)
    totals=np.bincount(index[include],weights=np.asarray(values)[include],minlength=size)
    return (weights@totals)/(weights@counts)

def threshold_checks(scores,test,events,index,weights,destination):
    """输入分数、决策和到达、配对权重及目录。保存四档阈值的提前量、告警和假警计数。"""
    positions,adjacent=opportunities(test,events)
    leads=pd.DataFrame(index=events.index)
    leads['active_possible']=longest(positions,np.ones(len(test),bool))
    leads['start_possible']=longest(positions,adjacent)
    curves,burden,combined,draws=[],[],[],[]
    for percentile in [80,85,90,95]:
        false_rates={}
        for model in MODELS:
            cut=scores[model].rolling('365D',closed='left').quantile(percentile/100).loc[test.index]
            active=test[model]>=cut
            if percentile==80:
                assert (active==(test[model]>=test[model+'_threshold'])).all(), '原告警无法重现'
            # 缺测后首个小时是否刚进入告警未知，不能把它标作新告警。
            start=adjacent & active & ~active.shift(1,fill_value=False)
            leads['active_'+model]=longest(positions,active)
            leads['start_'+model]=longest(positions,start)
            if percentile==80:
                assert np.array_equal(leads['active_'+model]>0,events[model]), '覆盖率与原表不一致'
            false_start=start & ~test.positive
            false_rates[model]=1000*hourly_average(false_start,index,weights,adjacent.to_numpy())
            burden.append(dict(percentile=percentile,model=model,hours=len(test),alert_hours=int(active.sum()),
                               fraction=active.mean(),positive_alert_hours=int((active&test.positive).sum()),
                               precision=test.positive[active].mean(),adjacent_hours=int(adjacent.sum()),
                               starts=int(start.sum()),true_starts=int((start&test.positive).sum()),
                               false_starts=int(false_start.sum()),false_per_1000=false_rates[model][0]))
        delta=false_rates['muons']-false_rates['baseline']
        lower,upper=bounds(delta)
        for row in burden[-2:]:
            row.update(paired_false_change=delta[0],lower=lower,upper=upper)
        for kind in ['active','start']:
            rows,samples=lead_profile(leads,positions,index,weights,percentile,kind)
            curves.extend(rows)
            draws.extend(samples)
        combined.append(leads.assign(percentile=percentile))
    simultaneous(curves,draws)
    pd.DataFrame(curves).to_csv(destination/'lead_profile.csv',index=False)
    pd.DataFrame(burden).to_csv(destination/'alert_burden.csv',index=False)
    pd.concat(combined).to_csv(destination/'event_leads.csv')

def fit_calibration(probability,labels):
    """输入 (T,) 概率和 0/1 标签。返回 logit(观测频率) 对 logit(概率) 的截距和斜率。"""
    assert ((probability>0)&(probability<1)).all(), '概率需要严格介于零和一之间'
    x=logit(np.asarray(probability)).reshape(-1,1)
    fitted=LogisticRegression(penalty=None,solver='lbfgs',tol=1e-11,max_iter=2000).fit(x,labels)
    return float(fitted.intercept_[0]),float(fitted.coef_[0,0])

def calibration(scores,test,index,weights,destination):
    """输入固定模型评分、评估集和块权重。返回逐模型校准结果，保存分箱表与逐年校准参数。"""
    report={}
    bins,yearly=[],[]
    labels=test.positive.to_numpy(float)
    errors={}
    edges=[0,.01,.02,.04,.08,1]
    for model in MODELS:
        original=test[model].to_numpy()
        intercept,slope=fit_calibration(original,labels)
        for low,high in zip(edges[:-1],edges[1:]):
            inside=(original>=low)&(original<high)
            frequency=hourly_average(labels,index,weights,inside)
            lower,upper=bounds(frequency)
            bins.append(dict(model=model,low=low,high=high,n=int(inside.sum()),positive=int(labels[inside].sum()),
                             predicted=original[inside].mean(),observed=frequency[0],lower=lower,upper=upper))
        # 再校准仅作对照。只能用截至上一年、已留足标签和 72 小时缓冲的历史小时。
        corrected=np.full(len(test),np.nan)
        for year in range(2018,2026):
            cutoff=pd.Timestamp(year=year,month=1,day=1,tz='UTC')
            past=scores.loc[scores.index+85*HOUR<=cutoff]
            constant,coefficient=fit_calibration(past[model],past.positive)
            subset=test.index.year==year
            corrected[subset]=expit(constant+coefficient*logit(original[subset]))
            yearly.append(dict(model=model,year=year,train_n=len(past),last_decision=past.index[-1],
                               intercept=constant,slope=coefficient))
        errors[model]=hourly_average((original-labels)**2,index,weights)
        errors[model+'_updated']=hourly_average((corrected-labels)**2,index,weights)
        change=errors[model+'_updated']-errors[model]
        report[model]=dict(mean_probability=original.mean(),event_frequency=labels.mean(),intercept=intercept,
                           slope=slope,brier=errors[model][0],updated_brier=errors[model+'_updated'][0],
                           updated_minus_original=change[0],interval=bounds(change).tolist())
    delta=errors['muons_updated']-errors['baseline_updated']
    report['updated_pair']=dict(value=delta[0],interval=bounds(delta).tolist())
    pd.DataFrame(bins).to_csv(destination/'reliability.csv',index=False)
    pd.DataFrame(yearly).to_csv(destination/'annual_calibration.csv',index=False)
    (destination/'calibration.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    output=Path(sys.argv[1])
    output.mkdir(parents=True,exist_ok=True)
    scores,test,events,index,weights=read_sample()
    threshold_checks(scores,test,events,index,weights,output)
    calibration(scores,test,index,weights,output)

