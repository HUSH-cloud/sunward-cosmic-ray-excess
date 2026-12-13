"""目录：图 5 比较同一评分样本上加入缪子观测后的增量与配对区间。
运行 python figures/fig05_forecast.py build/figures，输出 fig5_forecast.pdf。
"""
import json
import numpy as np
from matplotlib.ticker import NullLocator
from style import BLUE, ORANGE, GRAY, RESULTS, plt, panel, save

windows=json.loads((RESULTS/'short_lead_forecast_icme_strict.json').read_text())['by_config']
figure,axes=plt.subplots(1,2,figsize=(6.72,2.75),sharey=True,gridspec_kw={'wspace':.11})
for axis,measure,scale,title,label in zip(axes,['auc_diff','hit_window_diff'],[1,100],
        ['(a)  Hourly discrimination','(b)  Event coverage'],['Change in ROC AUC','Change in coverage (pp)']):
    panel(axis,title)
    axis.axvline(0,color=GRAY,lw=1,ls='--')
    axis.axhspan(.5,1.5,color='#F2F6F8',zorder=-2)
    axis.axhspan(2.5,3.5,color='#F2F6F8',zorder=-2)
    for row,lead in enumerate([0,6,12,24]):
        estimate=windows[f'L{lead}_W12'][measure]['full + muon_selected - full']
        low,high=np.array(estimate['ci95'])*scale
        center=estimate['value']*scale
        axis.errorbar(center,3-row,xerr=[[center-low],[high-center]],fmt='o' if scale==1 else 'D',
                      capsize=3.7,color=BLUE if scale==1 else ORANGE,ms=5.4,lw=1.5)
    axis.set_yticks([3,2,1,0],['0–12','6–18','12–24','24–36'])
    axis.set_ylim(-.5,3.5)
    axis.yaxis.set_minor_locator(NullLocator())
    axis.set_xlabel(label)
axes[0].set_xlim(-.019,.083)
axes[0].set_xticks([0,.02,.04,.06,.08])
axes[1].set_xlim(-8,24)
axes[1].set_xticks([-5,0,5,10,15,20])
axes[0].set_ylabel('Forecast window (h)')
save(figure,'fig5_forecast.pdf')
