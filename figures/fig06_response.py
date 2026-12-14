"""目录：图 6 读取两个物理量的标准化秩残差，比较同一批事件的偏秩关系。
运行 python figures/fig06_response.py build/figures，输出 fig6_response.pdf。
"""
import numpy as np
import pandas as pd
import json
from style import BLUE, ORANGE, GRAY, RESULTS, plt, panel, save

data=pd.read_csv(RESULTS/'response_ranks.csv')
stats=json.loads((RESULTS/'intensity_physics.json').read_text())['barrier_vs_orientation']
figure,axes=plt.subplots(1,2,figsize=(6.7,3.03),sharey=True,gridspec_kw={'wspace':.105})
for axis,quantity,key,title in zip(axes,['decrease','storm'],['fd_depth','min_dst'],
                              ['(a)  Forbush decrease','(b)  Geomagnetic response']):
    panel(axis,title)
    axis.scatter(data.south,data[quantity],s=8.8,color=BLUE,alpha=.29,edgecolors='none')
    # 两个残差均已标准化，因此直线的斜率等于偏秩相关。地磁响应采用负的最低 Dst。
    rho=stats[f'rho({key}, south_fraction | vb_max)']['rho']
    if quantity=='storm':
        rho=-rho
    limits=np.array([data.south.min(),data.south.max()])
    axis.plot(limits,limits*rho,color=ORANGE,lw=1.85)
    axis.set_xlim(-1.92,1.92)
    axis.set_xticks([-1.5,-.75,0,.75,1.5],['−1.5','−0.75','0','0.75','1.5'])
    axis.set_ylim(-3.25,3.85)
    axis.text(.945,.885,f'n = {len(data)}',ha='right',transform=axis.transAxes,fontsize=10.8)
    axis.text(.055,.885,r'$\rho$ = '+f'{rho:.3f}',transform=axis.transAxes,fontsize=10.8)
axes[0].set_ylabel('Response (rank residual)')
figure.text(.51,-.035,'Southward field fraction $f_s$ (rank residual)',ha='center',fontsize=11.2)
save(figure,'fig6_response.pdf')
