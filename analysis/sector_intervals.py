"""目录：复算图 2a 的角区区间和图 4b 的共同窗口比较。
sector_series 从四站 80 份年表重建两个角区，axis_scores 仅比较两种方向都有效的评分。
运行 python analysis/sector_intervals.py . build external/gmdn_annual
输出 build/sector_intervals.csv 和 build/axis_scores.csv。原始年表由台网提供。
"""
import json
import os
from pathlib import Path
import sys
import tempfile
import numpy as np
import pandas as pd
from epoch_intervals import root, output, estimate_profile, analysis

sys.path.insert(0, str(root / 'src/secondary'))
from reproduce_directional_event_analyses import prepare_channels, stage_inputs

def sector_series(workspace, raw, index):
    """输入临时目录、年表目录和时间轴 (T,)。返回朝日和侧向逐小时残差，各形状为 (T,)。"""
    os.environ['NETWORK_CONFIG'] = 'clean_network'
    os.environ['GMDN_HEADER_LABELS'] = '0'
    source, results = stage_inputs(root/'data', workspace, rebuild_muon=True)
    sys.path.insert(0, str(source))
    calibration = root/'data/secondary/neutron_monitor_diurnal_calibration.json'
    (results/calibration.name).symlink_to(calibration)
    manifest = json.loads((root/'data/primary/muon_external_input_manifest.json').read_text())
    prepare_channels(workspace, raw, None, 'controls', manifest['modern'])
    import check_sunward_muon_contrast_robustness as controls
    residuals, weights, stations, views = controls.checks.load_muon_inputs(index)
    angles = controls.checks.pitch_angle(views, controls.vector_module.SUN_DIRECTION)
    return controls.cone_band_parts(residuals, weights, stations, angles)

def axis_scores(pairs, sun, field):
    """输入事件参照配对表、朝日和沿场方向差 (T,)。返回共同可用窗口的近段 AUC、配对差及区间表。"""
    windows = pd.concat([pairs.assign(tau=hour) for hour in analysis.NEAR_GUARDS])
    scores = analysis.score_pairs(windows, {'sun':sun, 'field':field})
    # 事件和参照分别筛选。两项分数均存在才进入该侧的汇总。
    for side in ['pos','neg']:
        columns = [side+'_sun', side+'_field']
        scores.loc[scores[columns].isna().any(axis=1), columns] = np.nan
    counts = scores[scores.k==0].groupby('tau').pos_sun.count().tolist()
    assert counts == [137,136,135], '共同窗口数量不符'
    point, draws = analysis.near_band_bootstrap(scores, ['sun','field'])
    rows = []
    for key in ['sun','field','difference']:
        if key=='difference':
            point[key] = point['sun'] - point['field']
            draws[key] = draws['sun'] - draws['field']
        lower, upper = np.percentile(draws[key], [2.5,97.5])
        rows.append(dict(axis=key, value=point[key], lower=lower, upper=upper))
    assert abs(point['difference']-0.1407)<0.00005, '方向轴差值与原分析不符'
    return pd.DataFrame(rows)

if __name__ == '__main__':
    # 第 1 步：按原始配对和观测时间轴重建两种方向评分。
    pairs = pd.read_csv(root/'data/validation/gmdn_pairs.csv', parse_dates=['arrival_utc','reference_utc'])
    pairs = pairs.rename(columns={'arrival_utc':'t_pos','reference_utc':'t_neg','reference_id':'k'})
    sun = pd.read_parquet(root/'data/primary/muon_sunward_and_antisunward_contrasts_hourly.parquet').set_index('time')
    field = pd.read_parquet(root/'data/secondary/muon_anisotropy_and_field_aligned_contrasts_hourly.parquet').set_index('time')
    assert sun.index.equals(field.index), '两种方向的时间轴必须一致'
    axis_scores(pairs, sun.E_sun.to_numpy(), -field.D_mu.to_numpy()).to_csv(output/'axis_scores.csv',index=False)
    # 第 2 步：按式中的同一组权重重建两个角区，逐小时验证方向差。
    with tempfile.TemporaryDirectory() as folder:
        cone, band = sector_series(Path(folder), Path(sys.argv[3]).resolve(), sun.index)
    assert np.allclose(cone-band, sun.E_sun, atol=1e-10, rtol=0, equal_nan=True), '角区差与原记录不符'
    # 第 3 步：复用图 2b 的 27 天分块抽样，逐箱检验原表。
    original = pd.read_csv(root/'results/epoch_parts.csv')
    profiles = []
    for key, values in [('cone_part',cone), ('band_part',band)]:
        profile = estimate_profile(pairs, values)
        profile['quantity'] = key
        archived = original[original.quantity==key].sort_values('bin_start')
        error = np.abs(profile.difference.to_numpy()-archived.difference.to_numpy()).max()
        print(key, '最大绝对误差', error)
        assert error < 1e-12, '角区均值与原表不符'
        profiles.append(profile)
    pd.concat(profiles).to_csv(output/'sector_intervals.csv', index=False)
