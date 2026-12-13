"""目录：核对新检验的逐事件表、统计量、方向投影和告警时间。
check_tree 比较两份结构化结果。check_files 核对逐事件及逐小时表。verify 检验直接物理和时序约束。
在仓库根目录运行 python tests/verify_validation.py build/validation。输出校验摘要，不写入文件。
"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parents[1]
ARCHIVE=ROOT/'results/validation'

def check_tree(actual,expected):
    """输入两个目录中同名 JSON 对象。递归比较字段名、计数和双精度结果。"""
    if isinstance(expected,dict):
        assert actual.keys()==expected.keys(),'统计量字段不一致'
        for key in actual:
            check_tree(actual[key],expected[key])
    else:
        np.testing.assert_allclose(actual,expected,atol=1e-8,rtol=1e-7)

def check_files(folder):
    """输入独立复算结果目录。比较所有归档表和附加分析的事件配对表。"""
    pairs=folder.parent/'gmdn_five_day_icme_reference_pairs.csv'
    pd.testing.assert_frame_equal(pd.read_csv(pairs),pd.read_csv(ROOT/'data/validation/gmdn_pairs.csv'))
    for original in ARCHIVE.glob('*.json'):
        check_tree(json.loads((folder/original.name).read_text()),json.loads(original.read_text()))
    for original in ARCHIVE.glob('*.csv'):
        pd.testing.assert_frame_equal(pd.read_csv(folder/original.name),pd.read_csv(original),
                                      check_exact=False,rtol=1e-7,atol=1e-8)

def verify(folder):
    """输入新结果所在目录。用逐事件与逐小时文件独立核验正文中的分母、差值和有效时间。"""
    result=json.loads((folder/'validation.json').read_text())
    assert result['history']['final']['n']==127 and result['history']['total']==640,'早期样本数异常'
    assert result['shocks']['E_sun']['n']==56 and result['shocks']['matched']==57,'航天器匹配数异常'
    assert result['stations']['identical_no_brazil']['variant']['n']==99,'同通道样本数异常'
    decomposition=pd.read_csv(folder/'sector_projection.csv').dropna(subset=['measured'])
    assert len(decomposition)==139,'事件投影样本数异常'
    total=decomposition.parallel+decomposition.perpendicular+decomposition.residual
    assert (total-decomposition.measured).abs().max()<1e-10,'分量不能还原观测'
    events=pd.read_csv(folder/'rolling_events.csv',parse_dates=['event_hour'])
    hours=pd.read_csv(folder/'rolling_scores.csv',parse_dates=['time']).set_index('time')
    stats=json.loads((folder/'rolling_summary.json').read_text())
    assert len(events)==110 and len(hours.loc['2018':])==56781,'告警小时或事件数异常'
    for col in ['baseline','muons','no_history','no_history_muons']:
        threshold=hours[col].rolling('365D',closed='left').quantile(.8)
        np.testing.assert_allclose(hours[col+'_threshold'],threshold,atol=1e-9,rtol=1e-7,equal_nan=True)
        test=hours.loc['2018':]
        auc=roc_auc_score(test.positive,test[col])
        assert np.isclose(auc,stats[col]['auc']['value'],atol=1e-7),'独立排序检验失败'
        alarm=test[col]>=test[col+'_threshold']
        for j,moment in enumerate(events.event_hour):
            start=moment-pd.Timedelta(hours=12)
            stop=moment-pd.Timedelta(hours=1)
            assert int(alarm.loc[start:stop].any())==events.loc[j,col],'告警超出有效预报时段'
    assert events.baseline.sum()==49 and events.muons.sum()==64,'逐事件预报计数异常'
    print('Verified historical, shock, detector, projection and strictly prearrival tests.')

if __name__=='__main__':
    output=Path(sys.argv[1])
    check_files(output)
    verify(output)
