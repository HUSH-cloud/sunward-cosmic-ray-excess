"""目录：独立复核全部提前量、虚警、校准和 2026 年跨仪器检验。
运行 python tests/verify_forecast.py build/forecast。验证失败时报错，无文件输出。
check_release 比对全精度结果。check_alerts 以时间戳集合复核启动与覆盖。
check_calibration 校验分箱与训练时钟。check_transfer 从目录和两种仪器观测核验样本。
"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parents[1]
REFERENCE=ROOT/'results/forecast'
HOUR=pd.Timedelta(hours=1)

def match(actual,original):
    """输入重算与存档的 JSON 节点，核对键、文字和浮点数，失败时报错。"""
    if isinstance(original,dict):
        assert actual.keys()==original.keys(), '字段不一致'
        for key in original:
            match(actual[key],original[key])
    elif isinstance(original,list):
        assert len(actual)==len(original),'数组长度不一致'
        for value,saved in zip(actual,original):
            match(value,saved)
    elif isinstance(original,(float,int)):
        assert np.isclose(actual,original,atol=1e-8,rtol=1e-7), '数值不一致'
    else:
        assert actual==original, '标签不一致'

def check_release(folder):
    """输入复算目录，核验所有表格和 JSON 记录。"""
    for original in REFERENCE.iterdir():
        current=folder/original.name
        if original.suffix=='.json':
            match(json.loads(current.read_text()),json.loads(original.read_text()))
        elif original.suffix=='.csv':
            pd.testing.assert_frame_equal(pd.read_csv(current),pd.read_csv(original),check_exact=False,
                                          atol=1e-8,rtol=1e-7)

def check_alerts(folder,scores):
    """输入复算目录和历史分数表。以 UTC 时间集合重建四个阈值的 96 个配对比较。"""
    test=scores.loc['2018':'2025']
    events=pd.read_csv(ROOT/'results/validation/rolling_events.csv',parse_dates=['event_hour']).event_hour
    windows=[[time-h*HOUR for h in range(1,13)] for time in events]
    valid=set(test.index)
    adjacent={time for time in valid if time-HOUR in valid}
    positive=set(test.index[test.positive])
    burden=pd.read_csv(folder/'alert_burden.csv')
    profiles=pd.read_csv(folder/'lead_profile.csv')
    assert len(profiles)==96 and len(burden)==8, '提前量或阈值缺少一组'
    assert ((profiles.lower>=profiles.simultaneous_low)&(profiles.upper<=profiles.simultaneous_high)).all()
    for percentile in (80,85,90,95):
        indicators={}
        for model in ('baseline','muons'):
            cut=scores[model].rolling('365D',closed='left').quantile(percentile/100).loc[test.index]
            for time in test.index[::3000]:
                history=scores.loc[(scores.index>=time-365*24*HOUR)&(scores.index<time),model]
                assert np.isclose(cut.at[time],np.quantile(history,percentile/100)), '阈值越界'
            warned=set(test.index[test[model]>=cut])
            started={time for time in warned & adjacent if time-HOUR not in warned}
            row=burden[(burden.percentile==percentile)&(burden.model==model)].iloc[0]
            assert row.alert_hours==len(warned) and row.false_starts==len(started-positive)
            assert row.starts==len(started) and row.true_starts==len(started&positive)
            assert np.isclose(row.false_per_1000,len(started-positive)*1000/len(adjacent))
            indicators[model]={'active':warned,'start':started}
        for row in profiles[profiles.percentile==percentile].itertuples():
            eligible=valid if row.kind=='active' else adjacent
            sample=[set(times[row.minimum_hours-1:]) for times in windows]
            assert sum(bool(times & eligible) for times in sample)==row.events
            for model in indicators:
                hits=sum(bool(times & indicators[model][row.kind]) for times in sample)
                assert hits==getattr(row,model), '事件覆盖数不一致'
            assert np.isclose(row.change,(row.muons-row.baseline)/row.events)
    six=profiles[(profiles.percentile==80)&(profiles.minimum_hours==6)].set_index('kind')
    assert tuple(six.loc['active',['events','baseline','muons']])==(107,44,56)
    assert tuple(six.loc['start',['events','baseline','muons']])==(104,14,28)

def check_calibration(folder,scores):
    """输入复算目录及历史小时表，核对分箱频数、未来标签隔离和再校准误差。"""
    test=scores.loc['2018':'2025']
    report=json.loads((folder/'calibration.json').read_text())
    bins=pd.read_csv(folder/'reliability.csv')
    fits=pd.read_csv(folder/'annual_calibration.csv',parse_dates=['last_decision'])
    for model in ('baseline','muons'):
        table=bins[bins.model==model]
        assert table.n.sum()==len(test) and table.positive.sum()==test.positive.sum()
        for row in table.itertuples():
            selected=test[model].between(row.low,row.high,inclusive='left')
            assert selected.sum()==row.n and np.isclose(test.positive[selected].mean(),row.observed)
        squared=[]
        for row in fits[fits.model==model].itertuples():
            subset=test[test.index.year==row.year]
            assert row.last_decision+85*HOUR<=pd.Timestamp(year=row.year,month=1,day=1,tz='UTC')
            odds=subset[model]/(1-subset[model])
            probability=1/(1+np.exp(-row.intercept)*odds**(-row.slope))
            squared.extend((subset.positive-probability)**2)
        assert len(squared)==len(test) and np.isclose(np.mean(squared),report[model]['updated_brier'])

def check_transfer(folder):
    """输入复算目录，核对 2026 年缪子实测覆盖、目录事件和中子评分。"""
    status=json.loads((folder/'coverage_2026.json').read_text())
    assert status['muon_evaluation']=='unavailable' and status['valid_muon_sector']==status['valid_muon_dipole']==0
    data=ROOT/'data/primary'
    sectors=pd.read_parquet(data/'muon_sunward_and_antisunward_contrasts_hourly.parquet').set_index('time')
    assert sectors.loc['2026-01':'2026-06'].E_sun.notna().sum()==0
    params=json.loads((folder/'frozen_models.json').read_text())
    assert [len(model['names']) for model in params['models'].values()]==[25,35,27]
    frame=pd.read_csv(folder/'neutron_scores.csv',parse_dates=['time'])
    catalog=pd.read_csv(data/'merged_interplanetary_disturbance_arrivals.csv',parse_dates=['time'])
    events=catalog.loc[catalog.rc_icme_start.notna(),'time'].dt.floor('h')
    events=events[(events>=pd.Timestamp(status['begin']))&(events<pd.Timestamp(status['end_exclusive']))]
    assert len(frame)==3500 and len(events)==17
    assert frame.time.min()>=pd.Timestamp(status['begin']) and frame.time.max()+12*HOUR<pd.Timestamp(status['end_exclusive'])
    labels=np.zeros(len(frame),bool)
    report=json.loads((folder/'neutron_summary.json').read_text())
    windows=[]
    for time in events:
        mask=(frame.time<time)&(frame.time>=time-12*HOUR)
        labels |= mask.to_numpy()
        if mask.any():
            windows.append(mask)
    assert np.array_equal(labels,frame.positive) and len(windows)==16
    for model in ['baseline','neutron']:
        assert np.isclose(roc_auc_score(labels,frame[model]),report[model]['auc']['value'])
        assert sum(frame.loc[mask,model+'_alert'].any() for mask in windows)==report[model]['covered']
    assert not any('muon' in name for name in frame.columns), '两种仪器的评分混用'

if __name__=='__main__':
    folder=Path(sys.argv[1])
    scores=pd.read_csv(ROOT/'results/validation/rolling_scores.csv',parse_dates=['time']).set_index('time')
    check_release(folder)
    check_alerts(folder,scores)
    check_calibration(folder,scores)
    check_transfer(folder)
    print('Verified lead profiles, false starts, calibration, frozen models and the separate neutron replay.')

