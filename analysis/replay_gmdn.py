"""目录：用原始气压订正年表验证冻结的缪子模型。无原始文件时停止，不产生虚构分数。
运行 python analysis/replay_gmdn.py --raw external/gmdn_annual --year 2025 --output build/replay
可将年份改为 2026。此时须有采用相同仪器配置的 2026 年表。只评估前两个季度。
check_inputs 核对年表和时段。rebuild 重新拟合通道方向量。replay 载入既定系数并逐时验证。
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import tempfile
import numpy as np
import pandas as pd
from transfer_check import ROOT,score_period,HOUR
from rolling_alerts import prepare
sys.path.insert(0,str(ROOT/'src/primary'))
import muon_directional_observations as detector

def check_inputs(raw,year):
    """输入年表目录和目标年份。返回原始文件的校验清单。缺年、对应台站或通道变化时报错。"""
    checks=json.loads((ROOT/'data/primary/muon_external_input_manifest.json').read_text())['modern']
    needed=[f'{site}_{year}.txt' for site in ['Nagoya','Hobart','SaoMartinho']]
    missing=[name for name in needed if not (raw/name).is_file()]
    if missing:
        raise FileNotFoundError('缺少实测年表，无法评价缪子模型：'+', '.join(missing))
    for name,digest in checks.items():
        assert hashlib.sha256((raw/name).read_bytes()).hexdigest()==digest, '原始年表版本不一致：'+name
    for name in needed:
        rates=detector.parse_station_year(raw/name)
        site=name.split('_')[0]
        assert rates.index.is_unique and (rates.index.year==year).all(), '年表不属于目标年份'
        assert set(detector.GEOMETRY[site]).issubset(rates.columns), '通道名称变更，不能套用旧几何'
        assert (rates.notna().sum(axis=1)>=5).any(), '没有有效的台站观测'
        checks[name]=hashlib.sha256((raw/name).read_bytes()).hexdigest()
    return checks

def rebuild(raw,checks,start,stop):
    """输入原始目录、校验清单和半年边界，返回前 24 小时及半年内的角区差和偶极投影 (T,6)。"""
    import fit_muon_anisotropy_and_field_aligned_contrasts as fit
    detector.GRID_END=(stop-HOUR).strftime('%Y-%m-%d %H:%M')
    geometry,residual,sigma=detector.calibrate_channels(raw,checks)
    grid=pd.date_range(start-24*HOUR,stop,freq='h',inclusive='left')
    rates=residual.loc[grid]
    errors=sigma.loc[grid]
    sector=detector.modern_contrasts(geometry,rates,errors,grid)
    names,sites,vectors=detector.muon_geometry(geometry)
    # 每个小时的坐标旋转矩阵 (3,3) 乘以每一条通道的三维来向。
    rotations=fit.geo_to_gse_matrices(grid+HOUR/2)
    directions=np.einsum('tij,cj->tci',rotations,vectors)
    imf=pd.read_parquet(ROOT/'data/secondary/omni_imf_hourly.parquet')
    field=fit.sunward_field_direction(imf,grid)
    fitted=fit.muon_losscone(rates[names].to_numpy(),errors[names].to_numpy(),sites,directions,field)
    out=sector[['E_sun']].copy()
    for key in ['xi_amp','xi_perp','D_mu','xi_par']:
        out[key]=fitted[key]
    out['xi_x']=fitted['xi_vector'][:,0]
    assert out.loc[start:].dropna().shape[0]>0, '年表内无共同可用的角区和偶极观测'
    return out

def replay(raw,year,destination,workspace):
    """输入目录和年份。输出事件、小时、汇总、输入校验值。以 2025 年重建来验证流程。"""
    start=pd.Timestamp(year=year,month=1,day=1,tz='UTC')
    stop=pd.Timestamp(year=year,month=7,day=1,tz='UTC')
    checks=check_inputs(raw,year)
    table,base,muons,target,_,_=prepare(workspace)
    import forecast_short_lead_events as study
    features=rebuild(raw,checks,start,stop)
    mapping={'E_sun':'E_sun','xi_x':'xi_x','amp':'xi_amp','perp_amp':'xi_perp','E_field':'D_mu'}
    # 先有真实计数及来向再形成尾随特征。新年开始前的小时只能用于尾随基线。
    for name,key in mapping.items():
        for hours in [6,12]:
            features[f'mu_{name}_{hours}']=study.past(features[key],hours,'mean')
    for hours in [3,6,12]:
        features[f'mu_D{hours}']=study.past(features.D_mu,hours,'mean')
    features['mu_xipar6']=study.past(features.xi_par,6,'mean')
    columns=list(dict.fromkeys(muons+study.MUON_CONE))
    table.loc[start:stop-HOUR,columns]=features.loc[start:stop-HOUR,columns]
    keep=np.isfinite(table[base+muons+study.MUON_CONE+study.CR_FEATURES]).all(axis=1)
    valid=keep & target['risk'] & (table.index>=study.CALIBRATION_END) & (table.index<stop)
    params=json.loads((ROOT/'results/forecast/frozen_models.json').read_text())['models']
    assert params['muons']['names']==base+muons and params['baseline']['names']==base,'特征顺序改变'
    models={key:params[key] for key in ['baseline','muons']}
    events=table.index[target['events']]
    events=events[(events>=start)&(events<stop)]
    assert len(events)>0, '目标目录无覆盖'
    labels=pd.Series(target['y'],index=table.index)
    destination.mkdir(exist_ok=True,parents=True)
    name=f'gmdn_{year}'
    result=score_period(table.loc[valid],labels,events,models,destination,name,start,stop)
    if year==2025:
        old=pd.read_csv(ROOT/'results/validation/rolling_scores.csv',parse_dates=['time']).set_index('time')
        old=old.loc[(old.index>=start)&(old.index+12*HOUR<stop)]
        new=pd.read_csv(destination/(name+'_scores.csv'),parse_dates=['time']).set_index('time')
        assert new.index.equals(old.index),'重算有效时段与既有样本不一致'
        delta=(new[['baseline','muons']]-old[['baseline','muons']]).abs().max().max()
        assert delta<1e-8,'重算概率偏离既有样本'
        result['max_absolute_score_difference']=float(delta)
        result['identical_decisions']=bool(all((new[k+'_alert']==(old[k]>=old[k+'_threshold'])).all() for k in models))
        assert result['identical_decisions'],'重算告警决策不一致'
    result['checksums']=checks
    (destination/(name+'_summary.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--raw',type=Path,required=True)
    parser.add_argument('--year',type=int,choices=[2025,2026],required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        replay(args.raw,args.year,args.output,Path(work))

