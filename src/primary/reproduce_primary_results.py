"""目录：主研究的一键复算，从 17 站质量门控、方向差和实际事件重新抽取样本。
run_samples 生成四站 5/7 天隔离 ICME 和名古屋 5/7 天隔离结果；run_clock_check 复核实测激波时标。
seven_day_full_precision 计算全部七天隔离事件按原到达时刻的未舍入 AUC。
main 验证输入校验和并逐字段对照归档统计，输出事件、参照、实测激波匹配和全部区间。

运行：python src/primary/reproduce_primary_results.py --output 复算结果
默认从 ../../data/primary（相对于本文件）载入。--data 可显式传入同结构数据目录。
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd
import matched_event_analysis as analysis
import upstream_shock_timing as shock_clock

def run_samples(data_directory, output_directory):
    """输入逐小时观测目录和输出目录；输出不同事件组的 AUC 与 7 天配对表。"""
    # 第一步：逐小时中子网自行拟合，其可用性用于原来的事件和参照门控。缪子量仍使用冻结的物理定义。
    hourly = analysis.load_hourly(data_directory)
    arrays = analysis.prepare_arrays(hourly)
    shocks, _, all_times = analysis.load_disturbances(data_directory)
    era = shocks.time.ge(analysis.GMDN_START) & shocks.time.lt(analysis.GMDN_END)
    early = shocks.time.ge(analysis.SAMPLE_START) & shocks.time.lt(analysis.SAMPLE_END)
    assert shocks[early].is_icme.all(), '早期候选应全都来自 ICME 目录。'
    results = {}
    for label, filename, candidates, days, guards, bands in [
        ('gmdn_five_day_icme', 'muon_sunward_and_antisunward_contrasts_hourly.parquet', shocks[era], 5, analysis.SHORT_GUARDS, analysis.BANDS_SHORT),
        ('gmdn_seven_day_icme', 'muon_sunward_and_antisunward_contrasts_hourly.parquet', shocks[era & shocks.is_icme], 7, analysis.LONG_GUARDS, analysis.BANDS_LONG),
        ('nagoya_five_day', 'nagoya_2001_2005_directional_contrasts_hourly.parquet', shocks[early], 5, analysis.SHORT_GUARDS, analysis.BANDS_SHORT),
        ('nagoya_seven_day', 'nagoya_2001_2005_directional_contrasts_hourly.parquet', shocks[early], 7, analysis.LONG_GUARDS, analysis.BANDS_LONG)]:
        data = pd.read_parquet(data_directory / filename, columns=['time', 'E_sun']).set_index('time')
        assert data.index.equals(hourly.index), '缪子和中子网小时网格未对齐。'
        # 第二步：5 天样本先在全部到达上匹配，再取 ICME；7 天样本依照原设计先选 ICME，再匹配。
        pairs, census = analysis.build_pairs(arrays, list(candidates.time), all_times, guards=guards, isolation_days=days, seed=1)
        if label == 'gmdn_five_day_icme':
            pairs = pairs[pairs.t_pos.isin(candidates[candidates.is_icme].time)]
        scored = analysis.score_pairs(pairs, {'E_sun': data.E_sun.to_numpy()})
        stats = analysis.band_summary(scored, ['E_sun'], bands, n_boot=2000)['E_sun']
        results[label] = {'n_selected': int(pairs.event_id.nunique()), 'n_references': int((pairs.tau == 0).sum()), 'census_before_icme_subsetting': census, 'metrics': stats, 'input_observation_sha256': sha256((data_directory / filename).read_bytes()).hexdigest()}
        if label == 'nagoya_five_day':
            results[label]['original_one_sided_criterion'] = analysis.primary_test(scored)
        references = pairs.loc[pairs.tau.eq(0), ['event_id', 'k', 't_pos', 't_neg']].rename(columns={'k': 'reference_id', 't_pos': 'arrival_utc', 't_neg': 'reference_utc'})
        references.to_csv(output_directory / (label + '_reference_pairs.csv'), index=False)
        if label == 'gmdn_seven_day_icme':
            seven_day_pairs = references.copy()
        print(label, results[label]['n_selected'], stats['near_0to6h'], stats['near_minus_last'], flush=True)
    return results, seven_day_pairs


def seven_day_full_precision(pairs, hourly):
    """输入事件与参照配对表、逐小时 E_sun 序列，返回全体七天隔离事件的 AUC 及 95% 区间。"""
    # 这里用原目录时标。每个事件及其四个参照均作零偏移，保留全部 90 个事件。
    zero_shifts = pd.Series(pd.Timedelta(0), index=pairs.event_id.unique())
    positive, negative, blocks, _ = shock_clock.make_score_arrays(pairs, hourly, zero_shifts)
    # positive 的维度为 (提前量, 事件)，negative 多一个末维参照。
    # 所有提前量使用同一批抽取的 27 天区块，以保留近端与远端 AUC 的协方差。
    return shock_clock.block_intervals(
        blocks,
        lambda indices: shock_clock.pooled_metrics(positive[:, indices], negative[:, indices, :]),
    )


def run_clock_check(pairs, hourly, catalog_file, output):
    """输入重选 7 天配对、E_sun 小时序列、实测激波文件、产物目录；输出所有匹配与时标敏感性估计。"""
    catalogs = shock_clock.match_event_clocks(pairs, shock_clock.read_spacecraft_shocks(catalog_file))
    catalogs.to_csv(output / 'shock_timing_crossmatches.csv', index=False)
    retained = catalogs[catalogs.association.eq('unique')].set_index('event_id')
    selected = pairs[pairs.event_id.isin(retained.index)]
    results = {'counts': {k: int(v) for k, v in catalogs.association.value_counts().items()}, 'catalog_sha256': sha256(catalog_file.read_bytes()).hexdigest()}
    details = []
    for name, shift in [('original', pd.Series(pd.Timedelta(0), index=retained.index)), ('earlier', retained.earlier_clock_utc - retained.arrival_utc)]:
        pos, neg, blocks, scored = shock_clock.make_score_arrays(selected, hourly, shift)
        results[name] = shock_clock.block_intervals(blocks, lambda idx: shock_clock.pooled_metrics(pos[:, idx], neg[:, idx, :]))
        if name == 'earlier':
            rates, complete = shock_clock.paired_metrics(pos, neg)
            matched = shock_clock.block_intervals(blocks[complete.any(axis=1)], lambda idx: shock_clock.summarize_paired(rates[:, idx]))
            matched['n_complete_pairs'] = int(complete.sum())
            results['earlier_complete_within_event'] = matched
        scored['clock'] = name
        details.append(scored)
    pd.concat(details).to_csv(output / 'shock_timing_scores.csv', index=False)
    return results




def main():
    """输入数据目录及用户定义的输出目录，写入所有逐组时间、得分和区间，最后核验数值。"""
    parser = argparse.ArgumentParser(description=__doc__)
    default_data = Path(__file__).resolve().parents[2] / 'data' / 'primary'
    parser.add_argument('--data', type=Path, default=default_data)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.output.resolve() == args.data.resolve():
        raise ValueError('请选择与源数据不同的输出目录。')
    expected = json.loads((args.data / 'primary_result_reference.json').read_text())
    reference_hashes = json.loads((args.data / 'primary_input_hashes.json').read_text())
    for name, expected_hash in reference_hashes.items():
        actual_hash = sha256((args.data / name).read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            raise ValueError(f'输入 {name} 的 SHA-256 与随稿版本不同。')
    results, seven_day_pairs = run_samples(args.data, args.output)
    sunward_file = args.data / 'muon_sunward_and_antisunward_contrasts_hourly.parquet'
    hourly = pd.read_parquet(sunward_file, columns=['time', 'E_sun']).set_index('time').E_sun
    results['shock_clock'] = run_clock_check(seven_day_pairs, hourly, args.data / 'oliveira_interplanetary_shocks_2024.txt', args.output)
    output_file = args.output / 'primary_results.json'
    output_file.write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
    if results != expected:
        raise ValueError(f'记录数据已重算，但与归档值有差异；请检查 {output_file}。')
    full_precision = seven_day_full_precision(seven_day_pairs, hourly)
    full_precision_file = args.output / 'seven_day_icme_auc_full_precision.json'
    full_precision_file.write_text(json.dumps(full_precision, indent=2, allow_nan=False) + '\n')
    expected_full = json.loads((args.data / 'seven_day_icme_auc_full_precision_reference.json').read_text())
    if full_precision != expected_full:
        raise ValueError(f'七天隔离样本的未舍入结果与归档值有差异，请检查 {full_precision_file}。')
    print('已复现四站/名古屋各组和实测激波子样本的全部统计值、区间与样本数。')


if __name__ == '__main__':
    main()
