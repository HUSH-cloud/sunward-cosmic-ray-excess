"""目录：图 6 显示原时间窗对照、滚动阈值下的预警提前量和校准。
运行 python figures/fig06_forecast.py build/figures，输出 fig6_forecast.pdf。
上排读四个历史窗口的增量。下排读原 1–12 小时模型的逐事件覆盖率差和逐小时校准。
"""
import json
import numpy as np
import pandas as pd
from matplotlib.ticker import NullLocator
from style import BLUE, ORANGE, GRAY, TEAL, RESULTS, plt, panel, save

windows=json.loads((RESULTS/'short_lead_forecast_icme_strict.json').read_text())['by_config']
figure,grid=plt.subplots(2,2,figsize=(6.92,5.76),gridspec_kw={'wspace':.31,'hspace':.53})
axes=grid[0]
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

# 这里仍使用同一组 1–12 小时预测，横坐标只改变用来计分的最小提前量。
axis=grid[1,0]
panel(axis,'(c)  Minimum warning time')
leads=pd.read_csv(RESULTS/'forecast/lead_profile.csv')
curve=leads[(leads.percentile==80)&(leads.kind=='active')]
hours=curve.minimum_hours.to_numpy()
for low,high,color in [('simultaneous_low','simultaneous_high','#E1EEF2'),('lower','upper','#A5D2DC')]:
    axis.fill_between(hours,100*curve[low].to_numpy(),100*curve[high].to_numpy(),color=color,linewidth=0)
axis.axhline(0,color=GRAY,lw=1,ls='--')
axis.plot(hours,100*curve.change,'o-',color=TEAL,ms=4.6,mec='white',mew=.5)
axis.set(xlim=(.65,12.35),ylim=(-10,30),xticks=[1,3,6,9,12],yticks=[-10,0,10,20,30])
axis.set_xlabel('Minimum lead (h)')
axis.set_ylabel('Coverage gain (pp)')
axis.xaxis.set_minor_locator(NullLocator())

# 只有预测均值与观测频率相同时，点才落在对角线上。
axis=grid[1,1]
panel(axis,'(d)  Probability calibration')
curve=pd.read_csv(RESULTS/'forecast/reliability.csv')
axis.plot([0,15],[0,15],color=GRAY,ls='--',lw=1.1)
for key,color,shape,label in [('baseline',BLUE,'o','Baseline'),('muons',ORANGE,'D','With muons')]:
    part=curve[curve.model==key]
    size=6.2 if key=='baseline' else 4.1
    fill='white' if key=='baseline' else color
    axis.plot(part.predicted*100,part.observed*100,marker=shape,ms=size,mew=1.1,mfc=fill,color=color,label=label)
ticks=[0,3,6,9,12,15]
axis.set(xlim=(-.45,15.8),ylim=(-.5,15.8),xticks=ticks,yticks=ticks)
axis.set_xlabel('Mean forecast probability (%)')
axis.set_ylabel('Observed frequency (%)',labelpad=3)
axis.legend(loc='upper left',handlelength=1.55,borderaxespad=.35,handletextpad=.5)
save(figure,'fig6_forecast.pdf')
