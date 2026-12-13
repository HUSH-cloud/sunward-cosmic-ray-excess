"""目录：将垂直投影分解成径向在磁场垂面的投影及其正交方向，并交换配对磁场。
components 计算两项可相加的信号。matched_windows 逐小时互换事件和参照磁场。run 输出控制表。
运行 python analysis/projection_controls.py build/validation。所有量以百分点为单位。
"""
from pathlib import Path
import sys
import json
import pandas as pd
import numpy as np
from geometry_validation import EXTRA,DATA,mean_check
from transport_diagnostics import read_hours

def components(xi,ell,field):
    """输入三组 (T,3) 数组。返回观测算子在场横向子空间的信号及其正交分解 (T,3)。"""
    length=np.linalg.norm(field,axis=1)
    b=field/np.where(length>.5,length,np.nan)[:,None]
    cross=np.cross(b,[1.,0.,0.])
    angle=np.linalg.norm(cross,axis=1)
    # 恰好平行于 x 时，两个横向基矢不唯一，把这类小时保留为空值。
    drift_axis=cross/np.where(angle>1e-8,angle,np.nan)[:,None]
    plane_axis=np.cross(drift_axis,b)
    def projection(axis):
        """输入单位基 (T,3)。返回拟合偶极在此轴上对角区差的贡献 (T,)。"""
        return (xi*axis).sum(axis=1)*(ell*axis).sum(axis=1)
    plane=projection(plane_axis)
    drift=projection(drift_axis)
    ortho=(xi*ell).sum(axis=1)-projection(b)
    assert np.nanmax(abs(ortho-plane-drift))<1e-10,'角区投影在正交基下不闭合'
    return np.column_stack([ortho,plane,drift])

def matched_windows(pairs,response,vector,field):
    """输入五天样本的配对表及三组小时指标，输出同一小时支持下实测和互换磁场的事件差。"""
    times=[]
    for name in ['arrival_utc','reference_utc']:
        cutoff=pd.DatetimeIndex(pairs[name]).floor('h')
        times.append(cutoff.repeat(6)-pd.to_timedelta(np.tile([6,5,4,3,2,1],len(pairs)),unit='h'))
    hours=times[0].append(times[1])
    ell=response.reindex(hours)[['lx','ly','lz']].to_numpy()
    xi=vector.reindex(hours)[['xi_x','xi_y','xi_z']].to_numpy()
    magnetic=field.reindex(hours).to_numpy()
    actual=components(xi,ell,magnetic)
    switched=components(xi,ell,np.roll(magnetic,len(times[0]),axis=0))
    event,control=np.split(np.column_stack([actual,switched]),2)
    diff=(event-control).reshape(len(pairs),6,6)
    valid=np.isfinite(diff).all(axis=2)
    sums=np.where(valid[:,:,None],diff,0).sum(axis=1)
    count=valid.sum(axis=1)
    means=sums/np.where(count>=4,count,np.nan)[:,None]
    names=['perp','in_plane','cross','swapped','swapped_in_plane','swapped_cross']
    results=pd.DataFrame(means,columns=names,index=pairs.arrival_utc)
    results['field_change']=results.perp-results.swapped
    return results.groupby(level=0).mean()

def run():
    """输入输出目录，返回值为空。保存即时、三小时及六小时场轴下的分解。"""
    destination=Path(sys.argv[1])
    pairs=pd.read_csv(EXTRA/'gmdn_pairs.csv',parse_dates=['arrival_utc','reference_utc'])
    grid,response,vector,_=read_hours()
    field=pd.read_parquet(DATA/'secondary/omni_imf_hourly.parquet').set_index('time')
    result={}
    for length in [1,3,6]:
        magnetic=field[['Bx_gse','By_gse','Bz_gse']].rolling(length,min_periods=min(length,2)).mean()
        scores=matched_windows(pairs,response,vector,magnetic)
        scores.to_csv(destination/f'projection_{length}h.csv')
        result[str(length)]={key:mean_check(scores[key]) for key in scores}
    (destination/'projection_controls.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    run()
