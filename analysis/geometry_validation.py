"""目录：用 1980–2000 名古屋急始、现代四站、航天器激波和逐小时磁场检验方向差。
mean_check 按日历块估计事件均值与区间。historical 处理历史急始。stations 匹配台站覆盖。
pair_differences 提取逐事件差值。shock_geometry 和 field_partition 检验法向、倾角和磁场投影。
从根目录运行 python analysis/geometry_validation.py build/validation，生成 CSV 和 JSON。
"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'
EXTRA=DATA/'validation'
sys.path.insert(0,str(ROOT/'src/primary'))
import upstream_shock_timing as timing
DRAWS=5000
SEED=20261213

def block_ids(index):
    """输入带时区的时刻索引 (n,)，返回对应 27 日块号 (n,)。"""
    return np.asarray((pd.DatetimeIndex(index)-timing.CALENDAR_ORIGIN)//pd.Timedelta(days=27))

def interval(values):
    """输入重抽样结果 (B,)，返回两端百分位数。"""
    return np.quantile(values,[.025,.975]).tolist()

def mean_check(values,year_blocks=False):
    """输入按事件时间索引的序列 (n,)，返回事件数、正值数、均值和配对区间。"""
    sample=values.dropna().sort_index()
    groups=sample.index.year if year_blocks else block_ids(sample.index)
    totals=sample.groupby(groups).agg(['sum','size'])
    count=len(totals)
    weights=np.random.default_rng(SEED).multinomial(count,np.full(count,1/count),size=DRAWS)
    bootstrap=(weights @ totals['sum'].to_numpy())/(weights @ totals['size'].to_numpy())
    return dict(n=len(sample),blocks=count,positive=int((sample>0).sum()),value=float(sample.mean()),
                median=float(sample.median()),ci95=interval(bootstrap))

def historical(output):
    """输入输出目录。以每次急始为单位，事件减所有有效参照的均值，返回统计字典。"""
    windows=pd.read_csv(EXTRA/'historical_windows.csv',parse_dates=['event_utc'])
    sample=pd.DataFrame()
    for column in ['final','gap1','gap48','unit','anti']:
        table=windows.pivot(index='event_utc',columns='offset_days',values=column)
        before=table.loc[:,table.columns<0]
        after=table.loc[:,table.columns>0]
        control=table.drop(columns=0)
        eligible=before.notna().any(axis=1)&after.notna().any(axis=1)
        sample[column]=(table[0]-control.mean(axis=1)).where(eligible)
        if column=='final':
            sample['past_only']=(table[0]-before.mean(axis=1)).where(eligible)
            sample['balanced']=(table[0]-.5*(before.mean(axis=1)+after.mean(axis=1))).where(eligible)
            usable=table.loc[eligible & table[0].notna()]
            comparisons=usable.drop(columns=0).sub(usable[0],axis='index')
            wins=(comparisons<0).sum(axis=1)+.5*(comparisons==0).sum(axis=1)
            sample['concordance']=wins/comparisons.notna().sum(axis=1)
    sample['time_change']=sample.final-sample.gap48
    sample['unit_change']=sample.final-sample.unit
    sample.to_csv(output/'historical_pairs.csv')
    results={key:mean_check(sample[key]) for key in sample}
    results['year_blocks']=mean_check(sample.final,True)
    results['isolated']=len(sample)
    results['total']=json.loads((EXTRA/'source_files.json').read_text())['catalog_count']
    return results

def stations(output):
    """输入输出目录。各个对照都使用相同有效小时和参照，返回同一批事件下的成对结果。"""
    windows=pd.read_csv(EXTRA/'station_windows.csv',parse_dates=['arrival_utc'])
    means=windows.groupby('arrival_utc').mean(numeric_only=True)
    means.to_csv(output/'station_pairs.csv')
    results={}
    for name in means:
        if not name.endswith('_test'):
            continue
        label=name[:-5]
        left=means[label+'_full']
        right=means[name]
        assert left.isna().equals(right.isna()), '配对的事件缺测位置必须相同'
        results[label]={'full':mean_check(left),'variant':mean_check(right),'change':mean_check(right-left)}
    results['brazil_event_weight']=mean_check(means.brazil_share_event)
    results['brazil_reference_weight']=mean_check(means.brazil_share_reference)
    results['brazil_weight_change']=mean_check(means.brazil_share_event-means.brazil_share_reference)
    return results

def pair_differences(hourly,pairs,shift=None,gap=0):
    """输入小时序列 (T,k)、事件配对表、按事件编号记录的时标位移与间隔。输出 (事件,k) 组内差值。"""
    window=hourly.rolling(6,min_periods=4).mean().shift(1)
    offsets=pairs.event_id.map(shift) if shift is not None else pd.Timedelta(0)
    target=(pairs.arrival_utc+offsets-pd.Timedelta(hours=gap)).dt.floor('h')
    controls=(pairs.reference_utc+offsets-pd.Timedelta(hours=gap)).dt.floor('h')
    change=window.reindex(target).to_numpy()-window.reindex(controls).to_numpy()
    return pd.DataFrame(change,columns=hourly.columns,index=pairs.arrival_utc).groupby(level=0).mean()

def standard_ranks(matrix):
    """输入 (B,n) 的观测，每行转换为中心化且向量长度为一的平均秩。"""
    ranks=rankdata(matrix,axis=1)
    ranks=ranks-ranks.mean(axis=1,keepdims=True)
    return ranks/np.linalg.norm(ranks,axis=1,keepdims=True)

def rank_test(table,x,y):
    """输入逐事件表和两列名，输出 Spearman 相关、27 天块区间和双侧标签置换概率。"""
    d=table[[x,y]].dropna()
    a,b=d[x].to_numpy(),d[y].to_numpy()
    ar,br=standard_ranks(np.array([a,b]))
    observed=float(ar@br)
    rng=np.random.default_rng(SEED)
    orders=rng.permuted(np.tile(np.arange(len(d)),(49999,1)),axis=1)
    simulated=ar[orders] @ br
    probability=(1+int((abs(simulated)>=abs(observed)-1e-12).sum()))/50000
    ids=block_ids(d.index)
    blocks=np.unique(ids)
    members=[np.flatnonzero(ids==block) for block in blocks]
    # 分块抽样保留同一块内的全部事件，随后在每个抽样里重新排序。
    samples=rng.integers(0,len(blocks),size=(DRAWS,len(blocks)))
    indices=[np.concatenate([members[j] for j in draw]) for draw in samples]
    correlations=[]
    lengths=np.array([len(row) for row in indices])
    for size in np.unique(lengths):
        index=np.stack([indices[j] for j in np.flatnonzero(lengths==size)])
        correlations.extend((standard_ranks(a[index])*standard_ranks(b[index])).sum(axis=1))
    return dict(n=len(d),rho=observed,ci95=interval(correlations),p=probability)

def lateral_test(rows):
    """输入 (n,k) 含法向与各向异性变化的事件表。居中后计算横向点积，随机重排法向 49999 次。"""
    data=rows.dropna(subset=['xi_y','xi_z','ny','nz'])
    direction=-data[['ny','nz']].to_numpy()
    signal=data[['xi_y','xi_z']].to_numpy()
    direction=direction-direction.mean(axis=0)
    signal=signal-signal.mean(axis=0)
    score=(direction*signal).sum(axis=1)
    results=mean_check(pd.Series(score,index=data.index))
    rng=np.random.default_rng(SEED)
    orders=rng.permuted(np.tile(np.arange(len(data)),(49999,1)),axis=1)
    simulated=(direction[orders]*signal).sum(axis=2).mean(axis=1)
    results['p']=(1+int((abs(simulated)>=abs(score.mean())).sum()))/50000
    return results

def shock_geometry(pairs,output):
    """输入五天隔离配对和输出目录。检验六个激波量，始终使用两种时标中较早者。"""
    path=DATA/'primary/oliveira_interplanetary_shocks_2024.txt'
    shocks=timing.read_spacecraft_shocks(path)
    match=timing.match_event_clocks(pairs,shocks)
    cols={0:'shock_id',6:'nx',7:'ny',8:'nz',9:'impact',11:'obliquity',12:'speed',
          16:'alfven_mach',20:'density_ratio',22:'field_ratio'}
    properties=pd.read_csv(path,sep=r'\s+',comment='#',header=None,usecols=cols.keys()).rename(columns=cols)
    unique=match.loc[match.association=='unique'].merge(properties,on='shock_id',validate='one_to_one')
    assert unique.obliquity.between(0,90).all() and (unique.nx<0).all(),'激波法向或倾角超出物理范围'
    unique['tilt']=180-unique.impact
    assert np.allclose(-np.cos(np.radians(unique.tilt)),unique.nx,atol=.001), '法向投影与冲击角不一致'
    subset=pairs.loc[pairs.event_id.isin(unique.event_id)].copy()
    shifts=(unique.earlier_clock_utc-unique.arrival_utc).set_axis(unique.event_id)
    cone=pd.read_parquet(DATA/'primary/muon_sunward_and_antisunward_contrasts_hourly.parquet').set_index('time')
    vector=pd.read_parquet(DATA/'secondary/muon_anisotropy_and_field_aligned_contrasts_hourly.parquet').set_index('time')
    hourly=cone.join(vector[['xi_x','xi_y','xi_z']])
    values=pair_differences(hourly,subset,shifts)
    table=unique.set_index('arrival_utc').join(values)
    table['original']=pair_differences(cone,subset).E_sun
    table['gap1']=pair_differences(cone,subset,shifts,gap=1).E_sun
    table['gap48']=pair_differences(cone,subset,shifts,gap=48).E_sun
    table.to_csv(output/'spacecraft_pairs.csv')
    tests={name:rank_test(table,name,'E_sun') for name in
           ['obliquity','tilt','speed','alfven_mach','density_ratio','field_ratio']}
    ordered=sorted(tests,key=lambda name:tests[name]['p'])
    previous=0
    for i,key in enumerate(ordered):
        previous=min(1,max(previous,(len(ordered)-i)*tests[key]['p']))
        tests[key]['holm']=previous
    report={'matched':len(table),'within_coverage':int((match.association!='outside_coverage').sum()),
            'correlations':tests,'transverse':lateral_test(table)}
    for key in ['original','E_sun','gap1','gap48','xi_x','xi_y','xi_z']:
        report[key]=mean_check(table[key])
    report['time_change']=mean_check(table.E_sun-table.gap48)
    return report

def field_partition(pairs,output):
    """按小时将有符号太阳向一阶分量分为平行和垂直投影，返回共同时刻的事件均值。"""
    muon=pd.read_parquet(DATA/'secondary/muon_anisotropy_and_field_aligned_contrasts_hourly.parquet').set_index('time')
    field=pd.read_parquet(DATA/'secondary/omni_imf_hourly.parquet').set_index('time').reindex(muon.index)
    mean=field[['Bx_gse','By_gse','Bz_gse']].rolling(3,min_periods=2).mean().to_numpy()
    magnitude=np.linalg.norm(mean,axis=1)
    unit=mean/np.where(magnitude>.5,magnitude,np.nan)[:,None]
    vector=muon[['xi_x','xi_y','xi_z']].to_numpy()
    parallel=(unit*vector).sum(axis=1)
    valid=np.isfinite(parallel) & np.isfinite(muon.xi_par.to_numpy())
    assert np.allclose(abs(parallel[valid]),abs(muon.xi_par.to_numpy()[valid]),atol=1e-8), '平行分量与逐小时记录不一致'
    # 沿磁场投影后再取 x 分量，结果不依赖磁场极性。径向对照使用同一小时的实际 b_x。
    hourly=pd.DataFrame({'sun':vector[:,0], 'parallel':parallel*unit[:,0],
                         'radial_only':vector[:,0]*unit[:,0]**2},index=muon.index)
    hourly.loc[~valid]=np.nan
    hourly['perpendicular']=hourly.sun-hourly.parallel
    hourly['off_axis']=hourly.parallel-hourly.radial_only
    effects=pair_differences(hourly,pairs)
    assert np.nanmax(abs(effects.sun-effects.parallel-effects.perpendicular))<1e-10, '有符号投影不能加回总量'
    effects.to_csv(output/'field_projections.csv')
    return {key:mean_check(effects[key]) for key in effects}

def main():
    """从相对路径加载小时观测和配对表，输出各项检验结果与逐事件派生量。"""
    output=Path(sys.argv[1])
    output.mkdir(parents=True,exist_ok=True)
    pairs=pd.read_csv(EXTRA/'gmdn_pairs.csv',parse_dates=['arrival_utc','reference_utc'])
    assert pairs.arrival_utc.nunique()==140 and len(pairs)==560, '主样本配对数错误'
    result={'shocks':shock_geometry(pairs,output),'field':field_partition(pairs,output)}
    result.update(history=historical(output),stations=stations(output))
    (output/'validation.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    main()
