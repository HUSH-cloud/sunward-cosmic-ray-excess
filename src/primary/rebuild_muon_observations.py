"""目录：由提供方的现代 GMDN 年度原始率、名古屋大学旧格式重建两套逐小时方向差。
check_and_write 与随稿观测逐项比较有效掩码、时间、列名和数值；main 校验外部文件并重建。
运行 python rebuild_muon_observations.py --modern 现代年文件目录 --historic 名古屋旧格式目录 --output 新目录。
采用论文当前校正列标。训练标定仅到 2016 年，旧格式通过 2006 年重叠资料换算和校验。
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from muon_directional_observations import calibrate_channels, modern_contrasts, historic_contrasts


def check_and_write(rebuilt, data_directory, output_directory, name):
    """输入重算的 UTC 小时表、随稿观测路径和输出路径。返回最大绝对误差（百分点）及有效小时数。"""
    reference = pd.read_parquet(data_directory / name).set_index('time')
    pd.testing.assert_index_equal(rebuilt.index, reference.index, check_names=False)
    assert list(rebuilt.columns) == list(reference.columns), '方向差列与随稿参考不一致。'
    actual, expected = rebuilt.to_numpy(), reference.to_numpy()
    max_error = float(np.nanmax(np.abs(actual - expected)))
    assert np.allclose(actual, expected, rtol=0, atol=1.e-12, equal_nan=True), f'{name} 数值或缺失时段不一致。'
    rebuilt.reset_index(names='time').to_parquet(output_directory / name, index=False)
    return {'largest_absolute_difference_percent': max_error, 'valid_E_sun_hours': int(rebuilt.E_sun.count())}


def main():
    """输入现代/旧式年度观测路径、包内参照文件与输出目录；运行后给出逐小时重建结果和校验报告。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path(__file__).resolve().parents[2] / 'data' / 'primary')
    for flag in ('modern', 'historic', 'output'):
        parser.add_argument('--' + flag, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.output.resolve() == args.data.resolve():
        raise ValueError('请选择与随稿参考文件不同的输出目录。')
    files = json.loads((args.data / 'muon_external_input_manifest.json').read_text())
    for group, names in files.items():
        directory = getattr(args, group)
        present = {f.name for f in directory.glob('*.txt')}
        if not set(names).issubset(present):
            raise ValueError(f'{directory} 缺少随稿观测快照文件。')
        for name, expected in names.items():
            if sha256((directory / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f'{name} 与观测快照散列不同。')
    names_and_digests = files['modern']
    geometry, residual, errors = calibrate_channels(args.modern, names_and_digests)
    grid = pd.date_range('2001-01-01', '2026-08-31 23:00', freq='h', tz='UTC')
    modern = modern_contrasts(geometry, residual, errors, grid)
    historic = historic_contrasts(args.historic, args.modern, geometry, grid)
    report = {'four_station': check_and_write(modern, args.data, args.output, 'muon_sunward_and_antisunward_contrasts_hourly.parquet'),
              'nagoya_historic': check_and_write(historic, args.data, args.output, 'nagoya_2001_2005_directional_contrasts_hourly.parquet')}
    (args.output / 'muon_observation_rebuild_check.json').write_text(json.dumps(report, indent=2) + '\n')
    print(report, flush=True)


if __name__ == '__main__':
    main()
