"""目录：复算到达后宇宙线与地磁响应的偏秩相关。
residual_rank 扣除屏障强度的线性秩效应；generate 生成图 4 的两个散点图数据。
运行 python3 response_ranks.py . build，输出 response_ranks.csv 至指定的输出目录。
"""
import os
from pathlib import Path
import sys
import tempfile
import numpy as np
import pandas as pd
from scipy.stats import rankdata
root = Path(sys.argv[1]).resolve()
output = Path(sys.argv[2])
output.mkdir(exist_ok=True, parents=True)
sys.path.insert(0, str(root / 'src/secondary'))
from reproduce_secondary_analyses import stage_inputs

def residual_rank(values, barrier):
    """输入同长度的物理量和屏障代理量 (N,)，返回扣除屏障项后标准化的秩残差 (N,)。"""
    ranks = rankdata(values)
    # 第一列为截距，第二列为屏障强度的秩。@ 表示矩阵乘法。
    design = np.column_stack((np.ones(len(values)), rankdata(barrier)))
    coefficients = np.linalg.lstsq(design, ranks, rcond=None)[0]
    errors = ranks - design @ coefficients
    return errors / errors.std()

def generate(folder):
    """输入临时工作路径，返回同时具备两类响应和驱动的 905 个样本的标准化秩残差表。"""
    os.environ['NETWORK_CONFIG'] = 'clean_network'
    code, _ = stage_inputs(root/'data', folder)
    sys.path.insert(0, str(code))
    import analyze_forbush_decreases_and_storm_strength as study
    # 第 1 步：由小时序列重新生成事件表，仅保留有完整指标的行。
    shocks, _, times = study.load_disturbances()
    table = study.build_event_table(study.prepare_arrays(study.load_hourly()), shocks, times)
    sample = table.dropna(subset=['fd_depth','min_dst','vb_max','south_fraction'])
    assert len(sample)==905 and len(table)==931,'请检查扰动清单和逐小时资料'
    # 第 2 步：把 Dst 最小值取负，使纵坐标增加代表地磁响应增强。
    result = pd.DataFrame({'arrival':sample.t_arr})
    result['south'] = residual_rank(sample.south_fraction, sample.vb_max)
    result['decrease'] = residual_rank(sample.fd_depth, sample.vb_max)
    result['storm'] = residual_rank(-sample.min_dst, sample.vb_max)
    for name, target in [('decrease',0.0440),('storm',0.6156)]:
        rho = result.south.corr(result[name])
        print(name, rho)
        assert abs(rho-target)<0.00005, '偏秩相关与原研究结果不符'
    return result

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as location:
        data = generate(Path(location))
        data.to_csv(output / ('response_ranks.csv'), index=False)
