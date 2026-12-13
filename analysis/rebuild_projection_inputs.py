"""目录：重建每个小时的有效角区方向和运动效应敏感性输入。
effective_vectors 计算两角区平均来向之差。flow_residuals 在通道层面对径向流和轨道运动做灵敏度检验。
run 从已授权的现代台站年表读取观测，输出仅覆盖事件和参照时窗的衍生量。
运行 python analysis/rebuild_projection_inputs.py --modern GMDN --output build/source
"""
from pathlib import Path
import json
import hashlib
import argparse
import numpy as np
import pandas as pd
from rebuild_validation_inputs import ROOT,telescope,block_support,site_sums,merge

def effective_vectors(geometry,residual,sigma,times):
    """输入观测表、几何和待计算小时。输出每小时的方向差与三个方向余弦的加权差。"""
    rate,weight,sector,sites=block_support(residual,sigma,geometry,times)
    values=pd.DataFrame(index=times)
    values['observed']=merge(*site_sums(rate,weight,sector,sites))
    names,_,unit=telescope.muon_geometry(geometry)
    matrix=telescope.geo_to_gse_matrices(times+pd.Timedelta(minutes=30))
    view=np.einsum('tij,cj->tci',matrix,unit)
    for axis,name in enumerate(['lx','ly','lz']):
        values[name]=merge(*site_sums(view[:,:,axis],weight,sector,sites))
    assert values.lx.dropna().min()>=np.cos(np.pi/4)-.5-1e-8,'朝日与侧向投影的几何差越界'
    return values

def flow_residuals(geometry,residual,sigma,times):
    """输入台站几何和计数误差，返回同一时刻的未修正、理想运动项扣除后的网络方向差。
    令速度与坐标采用 km/s 和 GSE。用通道的中值刚度方向，假定响应为一。只作为敏感性试验。
    """
    order,sites,vectors=telescope.muon_geometry(geometry)
    grid=sigma.index
    flow=pd.read_parquet(ROOT/'data/primary/omni_hourly_2001_2026.parquet').set_index('time').V.reindex(grid)
    matrix=telescope.geo_to_gse_matrices(grid+pd.Timedelta(minutes=30))
    tables={'common_flow':{},'flow_removed':{}}
    for site in telescope.STATIONS:
        select=sites==site
        names=[name for name in order if geometry[name]['station']==site]
        # sigma = 100 / sqrt(N)，以此恢复计数，仅在内存中计算通道对数。
        log_rate=2*np.log(100/sigma[names])
        view=np.einsum('tij,cj->tci',matrix,vectors[select])
        speed=flow.to_numpy()[:,None]
        dipole=4.7*(speed*view[:,:,0]-30.*view[:,:,1])/299792.458
        for label in tables:
            logs=log_rate.copy()
            logs.loc[~np.isfinite(flow),:]=np.nan
            if label=='flow_removed':
                logs=logs-np.log1p(dipole)
            anomaly=logs.copy()
            for key in names:
                rates=logs[key].to_numpy()
                anomaly[key]=100*(rates-telescope.trailing_same_hour_median(rates))
            anomaly=anomaly.mask(anomaly.abs()>8)
            common=anomaly.median(axis=1).where(anomaly.notna().sum(axis=1)>=5).to_numpy()
            corrected=anomaly.copy()
            for key in names:
                corrected[key]=anomaly[key]-geometry[key]['g_common']*common
            steps=corrected.rolling(48,min_periods=24).median().shift(1).abs()>.4
            values=corrected.mask(steps).reindex(times)
            for key in names:
                tables[label][key]=values[key].to_numpy()
    result=pd.DataFrame(index=times)
    for label,columns in tables.items():
        frame=pd.DataFrame(columns,index=times)
        rate,weight,sector,sites=block_support(frame,sigma,geometry,times)
        result[label]=merge(*site_sums(rate,weight,sector,sites))
    return result

def run():
    """输入现代台站目录与输出目录。保存窗口内的有效观测方向与灵敏度检验量。"""
    parser=argparse.ArgumentParser()
    parser.add_argument('--modern',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((ROOT/'data/primary/muon_external_input_manifest.json').read_text())['modern']
    for filename,digest in manifest.items():
        assert hashlib.sha256((args.modern/filename).read_bytes()).hexdigest()==digest,'四站原始记录校验失败'
    geometry,residual,sigma=telescope.calibrate_channels(args.modern,manifest)
    pairs=pd.read_csv(ROOT/'data/validation/gmdn_pairs.csv')
    stop=pd.DatetimeIndex(pd.to_datetime(pd.concat([pairs.arrival_utc,pairs.reference_utc]),utc=True)).floor('h')
    hours=stop.repeat(6)-pd.to_timedelta(np.tile([6,5,4,3,2,1],len(stop)),unit='h')
    times=hours.unique().sort_values()
    original=effective_vectors(geometry,residual,sigma,times)
    controls=flow_residuals(geometry,residual,sigma,times)
    result=original.join(controls)
    result.index.name='time'
    result.to_csv(args.output/'viewing_response.csv',float_format='%.12g')

if __name__=='__main__':
    run()
