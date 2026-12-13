"""目录：用实测角区权重检验偶极子对朝日方向差的贡献，计算冲击运动与反射标度的对照。
read_hours 读取小时来向、各向异性与场。decompose 投影到角区。motion_check 比较理想运动项扣除前后。
additional_shocks 使用未参与主样本的激波核对速度关联。run 汇总并输出表格。
运行 python analysis/geometry_validation.py build/validation 后，执行 python analysis/transport_diagnostics.py build/validation。
"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from geometry_validation import DATA,EXTRA,mean_check,pair_differences,rank_test,timing

def read_hours():
    """输入公开数据目录。输出完整小时索引、方向响应、拟合的偶极和三小时场矢量。"""
    response=pd.read_csv(EXTRA/'viewing_response.csv',parse_dates=['time']).set_index('time')
    full=pd.read_parquet(DATA/'primary/muon_sunward_and_antisunward_contrasts_hourly.parquet').set_index('time')
    check=full.reindex(response.index)
    assert np.allclose(check.E_sun,response.observed,atol=1e-10,rtol=0,equal_nan=True),'重建角区对比有误'
    vector=pd.read_parquet(DATA/'secondary/muon_anisotropy_and_field_aligned_contrasts_hourly.parquet').set_index('time')
    field=pd.read_parquet(DATA/'secondary/omni_imf_hourly.parquet').set_index('time')
    smooth=field[['Bx_gse','By_gse','Bz_gse']].rolling(3,min_periods=2).mean()
    return full.index,response,vector.reindex(response.index),smooth

def decompose(response,vector,field):
    """输入角区响应和拟合向量 (n,3)、小时磁场。按相同方向定义分解实测角区差。"""
    xi=vector[['xi_x','xi_y','xi_z']].to_numpy()
    ell=response[['lx','ly','lz']].to_numpy()
    magnetic=field.reindex(response.index).to_numpy()
    norm=np.linalg.norm(magnetic,axis=1)
    b=magnetic/np.where(norm>.5,norm,np.nan)[:,None]
    parallel=(xi*b).sum(axis=1)[:,None]*b
    perpendicular=xi-parallel
    result=pd.DataFrame(index=response.index)
    result['measured']=response.observed
    result['parallel']=(parallel*ell).sum(axis=1)
    result['perpendicular']=(perpendicular*ell).sum(axis=1)
    result['fitted']=(xi*ell).sum(axis=1)
    result['residual']=result.measured-result.fitted
    result['perp_minus_parallel']=result.perpendicular-result.parallel
    # 保留每小时 xi_x 和实际 b、视场，令横向两项为零，检查纯径向矢量本身的几何分配。
    result['radial_perp']=xi[:,0]*(ell[:,0]-b[:,0]*(ell*b).sum(axis=1))
    result['beyond_radial']=result.perpendicular-result.radial_perp
    result=result.dropna()
    assert np.max(abs(result.measured-result.residual-result.parallel-result.perpendicular))<1e-10,'方向差分解未闭合'
    return result

def motion_check(grid,response,pairs):
    """输入完整时间轴、理想运动检验和主样本配对，输出在相同数据支持下的逐事件对照。"""
    subset=response[['common_flow','flow_removed']].dropna().reindex(grid)
    effects=pair_differences(subset,pairs)
    effects['change']=effects.flow_removed-effects.common_flow
    return effects

def additional_shocks(output):
    """输入输出路径。用其他航天器激波探索速度与方向差的关联，参照候选按前后对称的整周偏移选取，至少需要一个有效参照。
    与原140事件间隔至少五天，前五天没有另一 Oliveira 激波。参照避开两表的记录和流界面。
    """
    input_file=DATA/'primary/oliveira_interplanetary_shocks_2024.txt'
    catalog=timing.read_spacecraft_shocks(input_file)
    params=pd.read_csv(input_file,sep=r'\s+',header=None,comment='#',usecols=[0,11,12])
    params.columns=['shock_id','obliquity','speed']
    merged=catalog.merge(params,on='shock_id')
    main=pd.DatetimeIndex(pd.read_csv(EXTRA/'gmdn_pairs.csv',parse_dates=['arrival_utc']).arrival_utc.unique())
    front=pd.DatetimeIndex(catalog.spacecraft_shock_utc)
    veto=front
    for name in ['merged_interplanetary_disturbance_arrivals','stream_interfaces']:
        moments=pd.read_csv(DATA/'primary'/(name+'.csv'),parse_dates=['time']).time
        veto=veto.union(pd.DatetimeIndex(moments))
    series=pd.read_parquet(DATA/'primary/muon_sunward_and_antisunward_contrasts_hourly.parquet').set_index('time')
    average=series.E_sun.rolling(6,min_periods=4).mean().shift(1)
    selected=[]
    for row in merged.itertuples():
        moment=row.spacecraft_shock_utc
        day=pd.Timedelta(days=1)
        if moment<pd.Timestamp('2006-03-01',tz='UTC') or (abs(main-moment)<5*day).any():
            continue
        if ((front>=moment-5*day)&(front<moment)).any():
            continue
        value=average.get(moment.floor('h'),np.nan)
        controls=[]
        for offset in [-28,-21,-14,-7,7,14,21,28]:
            clock=moment+offset*day
            if ((veto>=clock-5*day)&(veto<=clock+3*day)).any():
                continue
            ref=average.get(clock.floor('h'),np.nan)
            if np.isfinite(ref):
                controls.append(ref)
        if controls and np.isfinite(value):
            selected.append(dict(utc=moment,shock_id=row.shock_id,speed=row.speed,obliquity=row.obliquity,
                                 E_sun=value-np.mean(controls),references=len(controls)))
    table=pd.DataFrame(selected).set_index('utc')
    assert (table.obliquity.between(0,90)&(table.speed>0)).all(),'目录参数异常'
    table.to_csv(output/'additional_shocks.csv')
    return table

def run():
    """命令行输入输出目录。保存方向分解、参考时刻与理想运动对照的数值及区间。"""
    output=Path(sys.argv[1])
    pairs=pd.read_csv(EXTRA/'gmdn_pairs.csv',parse_dates=['arrival_utc','reference_utc'])
    grid,response,vector,field=read_hours()
    series=decompose(response,vector,field)
    effects=pair_differences(series.reindex(grid),pairs)
    report={'sectors':{name:mean_check(effects[name]) for name in effects}}
    motions=motion_check(grid,response,pairs)
    report['motion']={name:mean_check(motions[name]) for name in motions}
    effects.join(motions).to_csv(output/'sector_projection.csv')
    report['closure']=float((effects.measured-effects.parallel-effects.perpendicular-effects.residual).abs().max())
    # 文献反射标度和附加样本均为观察过六项结果之后的后续分析，不属于原六项检验。
    primary=pd.read_csv(output/'spacecraft_pairs.csv',parse_dates=['arrival_utc']).set_index('arrival_utc')
    extra=additional_shocks(output)
    for label,table in [('matched',primary),('additional',extra)]:
        table['projected_speed']=table.speed*np.cos(np.radians(table.obliquity))
        report[label]={'mean':mean_check(table.E_sun)}
        for name in ['speed','projected_speed','obliquity']:
            report[label][name]=rank_test(table,name,'E_sun')
    (output/'transport.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    run()
