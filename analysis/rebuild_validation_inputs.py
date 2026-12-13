"""目录：重建台站检验所需的派生观测和历史急始配对。仅在从原始观测重建时需要。
read_onsets 解析年表，make_history 计算旧格式名古屋小时方向差，pair_history 配对事件和参照。
modern_windows 在四站上计算相同台站、通道、小时的对照，保存每个事件与参照的差。
运行 python analysis/rebuild_validation_inputs.py --modern GMDN --old OLD --ssc SSC --output build/source
输入为提供方原表目录，输出仅含派生量和来源校验值。
"""
import argparse
from pathlib import Path
import sys
import json
import hashlib
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/primary'))
import muon_directional_observations as telescope

def read_onsets(folder):
    """输入 1979–2001 年 Ebro 急始年表目录。返回排序的 UTC 索引，保留小数分钟。"""
    times = []
    for year in range(1979, 2002):
        path = folder / f'ssc_{year}_d.txt'
        rows = path.read_bytes().decode('latin1').splitlines()
        for line in rows:
            if not re.match(r'^\s*\d{4}\s+\d', line):
                continue
            fields = re.match(r'^\s*(\d{4})\s+(\d{1,2})\s+(\d{1,2})\s+(\d{1,2})[: ]+(\d{1,2}(?:\.\d+)?)', line)
            assert fields, '急始记录缺失日期或时间'
            y, m, d, h = [int(x) for x in fields.groups()[:4]]
            minute = float(fields.group(5))
            assert y == year and 0 <= h < 24 and 0 <= minute < 60, '急始时刻越界'
            stamp = pd.Timestamp(year=y, month=m, day=d, hour=h, tz='UTC')
            times.append(stamp + pd.Timedelta(seconds=round(minute * 60)))
    dates = pd.DatetimeIndex(times).sort_values()
    assert not dates.has_duplicates, '急始列表存在重复时刻'
    return dates

def make_history(old, modern, geometry):
    """输入旧格式年表和现代计数目录、校正后的几何字典。返回 1980–2000 小时方向差表。"""
    # 1979 年 9 月更换符合系统。读取 1979 年表以形成尾随基线，1980 年起计分。
    telescope.CONFIRMATION_YEARS = tuple(range(1979, 2001))
    grid = pd.date_range('1979-01-01', '2000-12-31 23:00', freq='h', tz='UTC')
    records = telescope.historic_contrasts(old, modern, geometry, grid)
    return records.loc['1980':'2000', ['E_sun', 'E_sun_unit', 'E_antisun']]

def pair_history(dates, observations):
    """输入急始时刻和历史小时表，返回候选急始及其参照的窗口平均值。每组最多九个候选时刻。"""
    records = []
    averages = observations.rolling(6, min_periods=4).mean().shift(1)
    events = dates[(dates.year >= 1980) & (dates.year <= 2000)]
    for index, event in enumerate(events):
        if ((dates >= event - pd.Timedelta(days=5)) & (dates < event)).any():
            continue
        for offset in range(-28, 29, 7):
            clock = event + pd.Timedelta(days=offset)
            if offset and ((dates >= clock-pd.Timedelta(days=5)) & (dates <= clock+pd.Timedelta(days=3))).any():
                continue
            end = clock.floor('h')
            row = dict(event_id=index, event_utc=event, offset_days=offset)
            for column, gap, key in [('E_sun', 0, 'final'), ('E_sun', 1, 'gap1'), ('E_sun', 48, 'gap48'),
                                     ('E_sun_unit', 0, 'unit'), ('E_antisun', 0, 'anti')]:
                row[key] = averages[column].get(end-pd.Timedelta(hours=gap), np.nan)
            records.append(row)
    return pd.DataFrame(records), len(events)

def block_support(residual, errors, geometry, index, values=None):
    """输入通道残差和误差、仪器几何、所需时刻。返回残差、权重与角区号，形状均为 (小时, 通道)。"""
    names, sites, vectors = telescope.muon_geometry(geometry)
    matrix = residual if values is None else values
    rate = matrix[names].reindex(index).to_numpy(float)
    sigma = errors[names].reindex(index).to_numpy(float)
    rotation = telescope.geo_to_gse_matrices(index + pd.Timedelta(minutes=30))
    view = np.einsum('tij,cj->tci', rotation, vectors)
    theta = telescope.pitch_angle(view, telescope.SUN_DIRECTION)
    sector = np.where(theta <= 45, 1, np.where((theta >= 60) & (theta <= 120), 2, 0))
    weight = np.where(np.isfinite(sigma) & np.isfinite(rate), 1/(sigma**2 + 0.10**2), 0)
    return rate, weight, sector, sites

def site_sums(rate, weight, sector, sites):
    """输入逐小时通道表 (T,C) 和台站归属 (C,)。输出方向差和合并权重 (T,4)。"""
    parts, weights = [], []
    for station in telescope.STATIONS:
        use = sites == station
        cone, w_cone = telescope.weighted_group_mean(rate[:,use], weight[:,use], sector[:,use] == 1)
        band, w_band = telescope.weighted_group_mean(rate[:,use], weight[:,use], sector[:,use] == 2)
        total = w_cone+w_band
        parts.append(np.nan_to_num(cone-band))
        weights.append(np.divide(w_cone*w_band, total, out=np.zeros_like(total), where=total>0))
    return np.array(parts).T, np.array(weights).T

def merge(parts, weights):
    """输入 (T,4) 各站差值与权重，输出合并序列 (T,)，全缺测时保留空值。"""
    total = weights.sum(axis=1)
    return np.divide((parts*weights).sum(axis=1), total, out=np.full(len(parts), np.nan), where=total>0)

def same_hours(left, right):
    """输入两列同长逐小时观测，返回每个六小时窗在两列共同小时上的均值。至少四个有效小时。"""
    valid = np.isfinite(left) & np.isfinite(right)
    result = []
    for values in (left,right):
        series = np.where(valid,values,0).reshape(-1,6)
        count = valid.reshape(-1,6).sum(axis=1)
        result.append(np.where(count>=4,series.sum(axis=1)/np.maximum(count,1),np.nan))
    return result

def modern_windows(geometry, residual, sigma, pairs):
    """输入通道表和 560 对时刻。输出多种仪器限制下每对事件及其参照的六小时差。"""
    def hours(field):
        """输入配对表的时刻列名，输出每行最后六个完整小时的索引。"""
        stop = pd.to_datetime(pairs[field],utc=True).dt.floor('h')
        return pd.DatetimeIndex(stop.repeat(6)) - pd.to_timedelta(np.tile([6,5,4,3,2,1],len(pairs)),unit='h')
    stamps = hours('arrival_utc').append(hours('reference_utc'))
    rate, weight, sector, sites = block_support(residual,sigma,geometry,stamps)
    parts, weights = site_sums(rate,weight,sector,sites)
    full = merge(parts,weights)
    expected = pd.read_parquet(ROOT/'data/primary/muon_sunward_and_antisunward_contrasts_hourly.parquet').set_index('time')
    assert np.allclose(full,expected.E_sun.reindex(stamps),atol=1e-10,rtol=0,equal_nan=True), '台站合并未恢复原始观测'
    result = pairs.copy()
    def record(label, augmented):
        """输入对照名称和逐小时序列。保存相同支持集上的完整网与变体差值。"""
        joint_full, joint_change = same_hours(full,augmented)
        for prefix,values in [('full',joint_full),('test',joint_change)]:
            event, ref = np.split(values,2)
            result[label+'_'+prefix] = event-ref
    record('equal',(merge(parts,(weights>0).astype(float))))
    for col,station in enumerate(telescope.STATIONS):
        dropped = weights.copy()
        dropped[:,col] = 0
        record('omit_'+station, merge(parts,dropped))
    brazil = telescope.STATIONS.index('SaoMartinho')
    fraction = np.divide(weights[:,brazil],weights.sum(axis=1),out=np.full(len(full),np.nan),where=weights.sum(axis=1)>0)
    for label,portion in zip(('event','reference'),np.split(fraction,2)):
        result['brazil_share_'+label] = pd.DataFrame(portion.reshape(-1,6)).mean(axis=1)
    contribution = np.where(np.isfinite(fraction),fraction*parts[:,brazil],np.nan)
    record('brazil_component',contribution)
    # 严格匹配：每一对时刻使用同一通道、同一角区和相同的保守权重。
    w_e,w_r = np.split(weight,2)
    g_e,g_r = np.split(sector,2)
    common = np.where(g_e==g_r,np.minimum(w_e,w_r),0)
    exact_parts,exact_weights = site_sums(rate,np.concatenate([common,common]),sector,sites)
    exact = merge(exact_parts,exact_weights)
    a,b = np.split(exact,2)
    reference_a,reference_b = same_hours(*np.split(np.where(np.isfinite(exact),full,np.nan),2))
    value_a,value_b = same_hours(a,b)
    result['identical_full'] = reference_a-reference_b
    result['identical_test'] = value_a-value_b
    # 用完全相同的台站和方向通道，再去掉巴西，避免只比较不同地方时。
    exact_weights[:,brazil] = 0
    a,b = np.split(merge(exact_parts,exact_weights),2)
    value_a,value_b = same_hours(a,b)
    result['identical_no_brazil_test'] = value_a-value_b
    ref_left,ref_right = np.split(full,2)
    value_a,value_b = same_hours(np.where(np.isfinite(a),ref_left,np.nan),np.where(np.isfinite(b),ref_right,np.nan))
    result['identical_no_brazil_full'] = value_a-value_b
    return result

def run():
    """输入命令行的三个来源目录与输出目录。产出两个压缩表和提供方文件清单。"""
    parser = argparse.ArgumentParser()
    for field in ['old','modern','ssc','output']:
        parser.add_argument('--'+field, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    manifest = json.loads((ROOT/'data/primary/muon_external_input_manifest.json').read_text())['modern']
    for filename,digest in manifest.items():
        assert hashlib.sha256((args.modern/filename).read_bytes()).hexdigest()==digest, '现代年表校验失败 '+filename
    geometry,residual,sigma = telescope.calibrate_channels(args.modern,manifest)
    pairs = pd.read_csv(ROOT/'data/validation/gmdn_pairs.csv')
    output = modern_windows(geometry,residual,sigma,pairs)
    # 使用 g=1 的通道校准重建对公共项响应的敏感性。
    original_response = telescope.common_mode_response
    try:
        telescope.common_mode_response = lambda anomalies,common,train: {k:1.0 for k in anomalies.columns}
        _,unit,errors = telescope.calibrate_channels(args.modern,manifest)
    finally:
        telescope.common_mode_response = original_response
    def hours(field):
        """输入列名，返回各事件窗口的时间索引。"""
        end = pd.to_datetime(pairs[field],utc=True).dt.floor('h')
        return pd.DatetimeIndex(end.repeat(6))-pd.to_timedelta(np.tile([6,5,4,3,2,1],len(pairs)),unit='h')
    times = hours('arrival_utc').append(hours('reference_utc'))
    means = []
    for table in (residual,unit):
        parts,weights = site_sums(*block_support(table,sigma,geometry,times))
        means.append(merge(parts,weights))
    for tag,avg in zip(('full','test'),same_hours(*means)):
        first,last = np.split(avg,2)
        output['unit_'+tag] = first-last
    output.to_csv(args.output/'station_windows.csv',index=False,float_format='%.12g')
    old_hours = make_history(args.old,args.modern,geometry)
    matches,total = pair_history(read_onsets(args.ssc),old_hours)
    matches.to_csv(args.output/'historical_windows.csv',index=False,float_format='%.12g')
    inventory = {'catalog_count':total,'modern':'See data/primary/muon_external_input_manifest.json'}
    for label,files in [('old',[args.old/f'nag{yr%100:02d}.txt' for yr in list(range(1979,2001))+[2006]]),
                        ('ssc',[args.ssc/f'ssc_{yr}_d.txt' for yr in range(1979,2002)])]:
        inventory[label] = {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    (args.output/'source_files.json').write_text(json.dumps(inventory,indent=2)+'\n')
    print('Historical list', total, 'isolated',matches.event_id.nunique())

if __name__=='__main__':
    run()
