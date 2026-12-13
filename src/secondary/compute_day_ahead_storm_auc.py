"""检验预先指定的次日磁暴目标：导入原有模型、风险集与评分办法，重算正文使用的一项配对差。

命令行输入：--analysis-src 为原分析的 src，环境变量 NETWORK_CONFIG 决定这次使用的中子台网。
输出：--output 指定 JSON，含全目录 Dst 暴数、合格小时数、基准与增量及其区间。
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from blockwise_forecast_intervals import lookback_intervals


def main():
    """输入命令行参数，在与原预先指定终点完全相同的风险集中计算 24 小时提前量的 AUC 差值。"""
    cli=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--analysis-src",required=True,type=Path)
    cli.add_argument("--output",required=True,type=Path)
    args=cli.parse_args()
    sys.path.insert(0,str(args.analysis_src.resolve()))
    import forecast_day_ahead_storm_onsets as model
    hourly=model.load_hourly()
    dst=hourly["Dst"].to_numpy()
    onsets=model.storm_onsets(dst)["onset"].to_numpy()
    imf=pd.read_parquet(Path(model.ROOT_DIR)/"data/proc/omni_imf_hourly.parquet")
    imf["time"]=pd.DatetimeIndex(imf["time"])
    table=model.feature_table(hourly,imf,onsets)
    lead=model.PRIMARY_LEAD
    assert lead==24 and model.WINDOW_H==24,"此独立脚本对应预先指定的 24–48 小时终点。"
    table["rec27"]=model.recurrence_feature(dst,lead,model.WINDOW_H)
    full=model.DST_FEATURES+model.L1_FEATURES+model.SEASON_FEATURES+model.ACTIVITY_FEATURES+["rec27"]
    all_columns=full+model.EXTENDED_FEATURES+model.CR_FEATURES
    index=np.arange(len(hourly))
    finite=np.isfinite(table[all_columns].to_numpy()).all(axis=1)
    past_count=hourly["Dst"].rolling(24,min_periods=1).count().shift(1).to_numpy()
    usable=finite & (index>=model.BURN_IN_H) & (index+lead+model.WINDOW_H<=len(hourly)) & (table["dst_min24"].to_numpy()>model.STORM_DST) & (past_count==24)
    is_test=np.asarray(hourly.index>=model.CALIBRATION_END)
    train=usable & ~is_test & (index+lead+model.WINDOW_H+model.FOLLOW_H<=int(np.argmax(is_test)))
    test=usable & is_test
    labels=model.window_labels(len(hourly),onsets,lead)
    scores={}
    for name,columns in [("full",full),("full and NM",full+model.CR_FEATURES)]:
        scores[name],_=model.fit_scores("logistic",table[columns].to_numpy(float),labels,train,test)
    days=((hourly.index-model.EPOCH)/pd.Timedelta(days=1)).to_numpy()
    point,boot=lookback_intervals(scores,labels[test],np.floor(days[test]/27).astype(int),model.N_BOOT)
    difference=boot["full and NM"]-boot["full"]
    result={"n_storms":len(onsets),"n_test_hours":int(test.sum()),"baseline_auc":point["full"],
            "augmented_auc":point["full and NM"],"auc_difference":{"value":round(point["full and NM"]-point["full"],4),
            "ci95":[round(float(v),4) for v in np.percentile(difference,[2.5,97.5])]},"n_boot":model.N_BOOT}
    print(json.dumps(result,indent=2))
    args.output.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
