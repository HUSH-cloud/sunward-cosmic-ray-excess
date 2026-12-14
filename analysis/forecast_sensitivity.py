"""目录：复算第四节中共同事件和滚动阈值下的特征消融。
fixed_models 对四个固定窗口分别拟合模型，shared_arrivals 重算共同事件的配对区间。
rolling_models 冻结训练期和历史阈值规则，rolling_comparison 比较四种特征组合。
summary 提取点估计及区间。run 汇总并写出统计量和两张逐事件表。
从项目根目录运行 python analysis/forecast_sensitivity.py build/forecast。
输出 forecast_sensitivity.json、common_arrivals.csv 和 rolling_ablation.csv。
"""
from pathlib import Path
import json
import sys
import tempfile
import numpy as np
import pandas as pd

import rolling_alerts
from blockwise_forecast_intervals import block_draws, forecast_intervals, rank_probabilities
from alert_evaluation import hourly_average, opportunities, read_sample

ROOT = Path(__file__).resolve().parents[1]
OFFSETS = (0, 6, 12, 24)
HOUR = pd.Timedelta(hours=1)


def summary(values):
    """输入含原估计及配对重抽值的向量 (2001,)，输出估计和逐点 95% 区间。"""
    assert np.isfinite(values).all(), '重抽统计量存在缺失'
    return dict(value=float(values[0]), ci95=np.quantile(values[1:], [.025, .975]).tolist())


def fixed_models(study, features, baseline, muons, events, lead):
    """输入原模型模块、逐小时特征、两组列名、到达小时下标和起始间隔。
    返回两模型评分、有效小时标签和时间轴、按到达小时索引的决策位置及完整目录时刻。
    """
    # 第 1 步：重建 27 天前的对应窗口，以免各预报跨度误用相同输入。
    hourly = study.load_hourly()
    catalog, _, _ = study.load_disturbances()
    arrivals = np.unique(np.floor((catalog.time - study.EPOCH) / HOUR).astype(int))
    features = features.copy()
    features['rec27'] = study.recurrence_feature(hourly.Dst.to_numpy(), lead, 12)
    since, counts = study.arrival_history(len(features), arrivals, lead, 12)
    features['hours_since_arrival'] = since
    features['rec27_arrivals'] = counts
    inputs = baseline + muons + study.MUON_CONE + study.CR_FEATURES
    complete = np.isfinite(features[inputs]).all(axis=1).to_numpy()
    times = features.index
    eligible = complete & (since >= 24) & (times >= study.MUON_START) & (times < study.MUON_END)
    train = eligible & (times + (lead + 12 + study.FOLLOW_H)*HOUR <= study.CALIBRATION_END)
    test = eligible & (times >= study.CALIBRATION_END)
    labels = study.window_labels(len(features), events, lead, 12)
    assert test.sum() == 63713, '固定窗口检验时数与原表不符'
    models = {}
    for name, columns in [('base', baseline), ('all', baseline + muons)]:
        models[name] = study.fit_scores('logistic', features[columns].to_numpy(float), labels, train, test)
    # 第 2 步：对每次到达求能覆盖它的全部有效决策位置。窗口左闭右开。
    windows = {}
    for arrival in times[events]:
        last = arrival - lead*HOUR
        first = last - 11*HOUR
        rows = times[test].get_indexer(pd.date_range(first, last, freq='h'))
        rows = rows[rows >= 0]
        if len(rows):
            windows[arrival] = rows
    return models, labels[test], times[test], windows, times[events]


def shared_arrivals(study, features, base, muons, events):
    """输入原模型模块、逐小时特征、两组列名与事件下标，输出四窗统计字典及共同事件表 (88 行)。"""
    fits = {}
    common = set(features.index[events])
    for lead in OFFSETS:
        fits[lead] = fixed_models(study, features, base, muons, events, lead)
        common.intersection_update(fits[lead][3])
    assert len(common) == 88, '四个窗口必须均有有效决策'
    event_table = pd.DataFrame(index=pd.DatetimeIndex(sorted(common), name='arrival_hour'))
    archive = json.loads((ROOT/'results/short_lead_forecast_icme_strict.json').read_text())['by_config']
    report = {}
    for lead in OFFSETS:
        models, labels, times, windows, catalog = fits[lead]
        original = archive[f'L{lead}_W12']
        assert len(windows) == original['n_events_window'], '完整样本事件数不一致'
        chosen = [windows[stamp] for stamp in event_table.index]
        for name, reference in [('base','full'), ('all','full + muon_selected')]:
            scores = models[name][0]
            # 先在所有检验小时确定阈值，只限制事件评分时的分母。
            alert = scores >= np.quantile(scores, .80)
            full_count = sum(alert[rows].any() for rows in windows.values())
            assert full_count == original['alarm_lead'][reference]['n_warned'], '完整样本获警数不一致'
            event_table[f'{name}_{lead}'] = [int(alert[rows].any()) for rows in chosen]
        # 每个事件归入其最后一个有效决策所在块。每次重抽均从完整小时样本重估阈值。
        blocks = ((times - study.EPOCH) // (27*24*HOUR)).to_numpy()
        last = times.get_indexer(catalog - lead*HOUR)
        intervals = forecast_intervals(models, labels, blocks, last[last >= 0], chosen,
                                       [('all','base')], 1000, seed=0)
        change = intervals['hit_window_diff']['all - base']
        counts = [int(event_table[f'{name}_{lead}'].sum()) for name in ('base','all')]
        assert abs((counts[1]-counts[0])/len(common) - change['value']) < .00005, '配对率与命中数不符'
        report[str(lead)] = dict(n=len(common), baseline=counts[0], muons=counts[1], coverage_gain=change)
    return report, event_table


def rolling_models(study, features, baseline, muons, target, train, test, reference):
    """输入训练与评分材料及原始小时表，返回四模型自 2017 年起的概率表 (63713 行，4 列)。"""
    sun = [name for name in muons if 'E_sun' in name]
    others = [name for name in muons if name not in sun]
    assert (len(sun),len(others)) == (2,8), '方向特征数量不符'
    scores = pd.DataFrame(index=features.index[test])
    assert scores.index.equals(reference.index), '检验时刻未对齐'
    assert np.array_equal(reference.positive, target['y'][test]), '到达标签不一致'
    for name, extra in [('baseline',[]),('sun',sun),('others',others),('muons',muons)]:
        values = features[baseline+extra].to_numpy(float)
        _, scores[name] = study.fit_scores('logistic', values, target['y'], train, test)
        if name in ('baseline','muons'):
            assert np.allclose(scores[name],reference[name],atol=1e-8,rtol=0), '原模型概率与存档不符'
    return scores


def rolling_comparison(scores, hours, events, index, weights):
    """输入概率、评估小时、事件、分块编号 (T,) 和块权重 (2001,B)，返回统计字典及逐事件获警表。"""
    positions, adjacent = opportunities(hours, events)
    labels = hours.positive.to_numpy(bool)
    # positions 中负数表示该小时无决策，先剔除再按事件判断。
    windows = [row[row>=0] for row in positions]
    event_weights = weights[:, index[positions.max(axis=1)]]
    complete = events.available_hours.to_numpy() == 12
    assert complete.sum() == 76, '十二个整点均有效的样本数改变'
    report = {}
    draws = {}
    hits = events[['available_hours']].copy()
    for name in scores:
        prob = scores.loc[hours.index,name].to_numpy()
        thresholds = rolling_alerts.past_alerts(scores[name].to_numpy(), scores.index)
        threshold = pd.Series(thresholds,index=scores.index).loc[hours.index].to_numpy()
        active = prob >= threshold
        starts = adjacent.to_numpy() & active & ~np.roll(active,1)
        false = starts & ~labels
        hits[name] = [int(active[rows].any()) for rows in windows]
        if name in ('baseline','muons'):
            assert np.array_equal(hits[name],events[name]), '原始告警无法重现'
        # @ 是矩阵乘法，按每个事件所属日历块的抽中次数加权。
        warned = hits[name].to_numpy()
        draws[name] = dict(
            auc=rank_probabilities(prob, labels, index, weights),
            coverage=(event_weights @ warned)/event_weights.sum(axis=1),
            complete_coverage=(event_weights @ (warned*complete))/(event_weights @ complete),
            false_per_1000=1000*hourly_average(false,index,weights,adjacent.to_numpy()))
        report[name] = dict(alert_hours=int(active.sum()), false_starts=int(false.sum()),
                            covered=int(warned.sum()), complete_covered=int(warned[complete].sum()),
                            auc=summary(draws[name]['auc']))
    for left, right in [('sun','baseline'),('others','baseline'),('muons','baseline'),
                        ('muons','sun'),('muons','others')]:
        row = dict(shared=int((hits[left]*hits[right]).sum()))
        for metric in draws[left]:
            row[metric] = summary(draws[left][metric]-draws[right][metric])
        report[left+'_minus_'+right] = row
    return report, hits


def run(output):
    """输入输出目录路径，在独立临时目录重建特征，写出共同样本、滚动告警与配对区间，无返回值。"""
    output.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory() as workspace:
        features, base, muons, target, train, test = rolling_alerts.prepare(Path(workspace))
        import forecast_short_lead_events as study
        fixed, common = shared_arrivals(study,features,base,muons,target['events'])
        reference, hours, events, index, weights = read_sample()
        scores = rolling_models(study,features,base,muons,target,train,test,reference)
        rolling, hits = rolling_comparison(scores,hours,events,index,weights)
        arrivals = features.index[target['events']]
        count = int(((arrivals.year>=2018)&(arrivals.year<=2025)).sum())
        assert count==124 and len(events)==111, '滚动检验样本不符'
    result = dict(common=fixed, rolling=rolling, catalog_count=count, evaluable=len(hits),
                  complete=int((hits.available_hours==12).sum()))
    common.to_csv(output/'common_arrivals.csv')
    hits.to_csv(output/'rolling_ablation.csv')
    (output/'forecast_sensitivity.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    run(Path(sys.argv[1]))
