"""按 27 天时间块复现原模型区间，用精确的配对计数减少重复排序。

目录：block_draws 生成相同随机抽样；rank_probabilities 计算 ROC-AUC；
lookback_intervals 计算回看实验；forecast_intervals 计算 AUC、Brier、命中率。
作为模块导入，输入是原模型给出的评分；不写文件。
"""
import numpy as np


def block_draws(block, n_boot, seed):
    """输入每小时的日历块编号 (n,)、抽样次数和种子；输出块下标 (n,) 与权重 (次数+1, 块数)。首行原样本。"""
    blocks, inverse = np.unique(block, return_inverse=True)
    rng = np.random.default_rng(seed)
    count = len(blocks)
    weights = np.ones((n_boot + 1, count), dtype=np.int64)
    for sample in range(1, n_boot + 1):
        selected = rng.choice(blocks, count, replace=True)
        weights[sample] = np.bincount(np.searchsorted(blocks, selected), minlength=count)
    return inverse, weights


def rank_probabilities(scores, labels, inverse, weights):
    """输入分数、阳性标签和每小时的块下标 (n,)，样本块权重 (k,b)；输出各次抽样的 AUC (k,)。

    对块 i 的阳性与块 j 的阴性，两两比较，胜记 1，平记 1/2。重抽时每一种比较重复
    w_i*w_j 遍，恰为扩展所有重复行后原 ROC-AUC 的定义。
    """
    blocks = weights.shape[1]
    win_counts = np.zeros((blocks, blocks), dtype=float)
    positive_scores = scores[labels]
    positive_blocks = inverse[labels]
    for j in range(blocks):
        negatives = np.sort(scores[(inverse == j) & ~labels])
        below = np.searchsorted(negatives, positive_scores, side="left")
        at_or_below = np.searchsorted(negatives, positive_scores, side="right")
        win_counts[:, j] = np.bincount(positive_blocks, weights=.5 * (below + at_or_below), minlength=blocks)
    n_pos = weights @ np.bincount(positive_blocks, minlength=blocks)
    n_neg = weights @ np.bincount(inverse[~labels], minlength=blocks)
    wins = np.sum((weights @ win_counts) * weights, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return wins / (n_pos.astype(float) * n_neg)


def lookback_intervals(scores, labels, block, n_boot=400, seed=0):
    """输入各模型评分 (n,)、标签、块编号；输出各模型点估计、全部自助估计 (n_boot,)。"""
    inverse, weights = block_draws(block, n_boot, seed)
    point, boot = {}, {}
    for name, score in scores.items():
        auc = rank_probabilities(score, labels, inverse, weights)
        point[name], boot[name] = auc[0], auc[1:]
    return point, boot


def forecast_intervals(models, labels, block, event_rows, event_windows, pairs, n_boot, seed=0, thin=1):
    """输入同原 paired_bootstrap；输出同结构的统计字典。仅支持本文不抽稀的全部小时。"""
    from forecast_day_ahead_storm_onsets import average_precision, ALARM_FRACTION
    assert thin == 1, "论文使用所有小时，不能稀疏抽样。"
    inverse, weights = block_draws(block, n_boot, seed)
    n_blocks = weights.shape[1]
    hour_counts = weights @ np.bincount(inverse, minlength=n_blocks)
    metrics = {key:{} for key in ["auc","brier","hit_strict","hit_window"]}
    for name, (score, prob) in models.items():
        metrics["auc"][name] = rank_probabilities(score, labels, inverse, weights)
        sums = np.bincount(inverse, weights=(prob-labels)**2, minlength=n_blocks)
        metrics["brier"][name] = (weights @ sums) / hour_counts
        # 一次排序，样本中排序位置上的累计个数由各块被抽中的次数给出。
        order = np.argsort(score)
        sorted_score, sorted_block = score[order], inverse[order]
        threshold = []
        for index, multiplicity in enumerate(weights):
            cumul = np.cumsum(multiplicity[sorted_block], dtype=np.int64)
            rank = (hour_counts[index]-1)*(1.0-ALARM_FRACTION)
            low, high = int(np.floor(rank)), int(np.ceil(rank))
            lo = sorted_score[np.searchsorted(cumul, low+1)]
            hi = sorted_score[np.searchsorted(cumul, high+1)]
            frac = rank-low
            value = lo+(hi-lo)*frac if frac < .5 else hi-(hi-lo)*(1.-frac)
            threshold.append(value)
        threshold = np.asarray(threshold)
        for key, event_scores, event_blocks in [
            ("hit_strict",score[event_rows],inverse[event_rows]),
            ("hit_window",np.array([score[w].max() for w in event_windows]),np.array([inverse[w[-1]] for w in event_windows],dtype=int))]:
            multiplicity = weights[:,event_blocks]
            alerted = event_scores[None,:] >= threshold[:,None]
            with np.errstate(divide="ignore",invalid="ignore"):
                metrics[key][name] = (alerted*multiplicity).sum(axis=1)/multiplicity.sum(axis=1)
    out={"n_events":len(event_rows),"n_hours":len(labels),"base_rate":round(float(labels.mean()),4)}
    def summarize(values):
        """输入首项为原样本的估计数组，返回四位小数中心值与百分位区间。"""
        pct=np.nanpercentile(values[1:],[2.5,97.5])
        return {"value":round(float(values[0]),4),"ci95":[round(float(v),4) for v in pct]}
    for key,by_model in metrics.items():
        out[key] = {name:summarize(values) for name,values in by_model.items()}
        out[key+"_diff"] = {f"{a} - {b}":summarize(by_model[a]-by_model[b]) for a,b in pairs}
    out["pr_auc"] = {name:round(average_precision(score,labels),4) for name,(score,_) in models.items()}
    return out
