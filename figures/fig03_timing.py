"""目录：图 3 逐个显示五天样本的配对差，并给出七天样本的时间对比。
运行 python figures/fig03_timing.py build/figures，输出 fig3_timing.pdf。
"""
import numpy as np
import pandas as pd
import json
from matplotlib.ticker import NullLocator
from style import RESULTS, BLUE, TEAL, GRAY, ORANGE, INK, plt, panel, save

data=pd.read_csv(RESULTS/'paired_contrasts.csv')
guards=json.loads((RESULTS/'sunward_muon_contrast_results.json').read_text())['iso7_icme']['scores']['E_sun']['by_guard']
figure,(left,right)=plt.subplots(1,2,figsize=(6.8,2.95),gridspec_kw={'wspace':.34})
panel(left,'(a)  Individual events')
panel(right,'(b)  Time before arrival')
# 排序只用于展示，负值与正值使用不同形状。纵轴保留同一物理单位。
values=np.sort(data.difference.to_numpy())
x=np.arange(1,len(values)+1)
left.axhline(0,color=GRAY,lw=.9,ls='--')
for mask,color,marker in [(values<=0,ORANGE,'s'),(values>0,TEAL,'o')]:
    left.scatter(x[mask],values[mask],marker=marker,s=10.5,edgecolors='none',color=color)
left.set_xlim(-3,len(x)+4)
left.set_xticks([1,35,70,105,140])
left.set_ylim(-.33,.73)
left.set_yticks([-.2,0,.2,.4,.6])
left.set_xlabel('Event rank')
left.set_ylabel('Paired contrast (pp)')
left.text(.065,.91,f'{sum(values>0)} of {len(values)} positive',fontsize=10,transform=left.transAxes,va='top',color=TEAL)
# 逐类排列，避免把短间隔处的多个误差棒叠在一起。纵轴为实际截止间隔。
right.axvline(.5,color=GRAY,ls='--',lw=1.0)
for row,entry in enumerate(guards.values()):
    center=entry['value']
    low,high=entry['ci95']
    right.errorbar(center,row,xerr=[[center-low],[high-center]],color=BLUE,fmt='o',ms=4.9,lw=1.3,capsize=3)
right.set_yticks(range(len(guards)),list(guards))
right.set_ylim(len(guards)-.4,-.6)
right.yaxis.set_minor_locator(NullLocator())
right.set_xlim(.38,.81)
right.set_xticks([.4,.5,.6,.7,.8])
right.set_ylabel('Window end to arrival (h)')
right.set_xlabel('ROC AUC')
save(figure,'fig3_timing.pdf')
