"""目录：图 2 读取 6 小时分箱和分块区间，画两个角区及合成方向差。
运行 python figures/fig02_epoch.py build/figures，输出 fig2_sunward_excess.pdf。
"""
import numpy as np
import pandas as pd
from style import BLUE, PURPLE, TEAL, INK, GRAY, RESULTS, plt, panel, save

components=pd.read_csv(RESULTS/'sector_intervals.csv')
profile=pd.read_csv(RESULTS/'epoch_intervals.csv')
centers=profile.bin_start.to_numpy()+3
sunward=components.query("quantity=='cone_part'").difference.to_numpy()
transverse=components.query("quantity=='band_part'").difference.to_numpy()
net=profile.difference.to_numpy()
assert np.allclose(net,sunward-transverse,atol=1e-12,rtol=0),'方向差应等于两分量之差'
figure,(top,bottom)=plt.subplots(2,1,figsize=(6.65,4.85),sharex=True,gridspec_kw={'hspace':.30})
for axis in (top,bottom):
    axis.set_xlim(-96,24)
    axis.axvspan(-6,0,color='#FAEAC9',zorder=-4)
    axis.axhline(0,color=GRAY,ls=':',lw=1,zorder=-2)
    axis.axvline(0,color=GRAY,ls='--',lw=1,zorder=-1)
    axis.set_xticks(np.arange(-96,25,12))
panel(top,'(a)  Changes relative to quiet intervals')
# 从原始通道独立重建分量。阴影使用与净差相同的分块抽样。
for name, color in [('cone_part',BLUE),('band_part',PURPLE)]:
    sector=components[components.quantity==name]
    assert np.array_equal(sector.bin_start, profile.bin_start), '两个角区须使用相同的时间箱'
    top.fill_between(centers,sector.lower.to_numpy(),sector.upper.to_numpy(),lw=0,color=color,alpha=.16)
top.plot(centers,sunward,'o-',ms=4.7,color=BLUE,markeredgecolor='white',markeredgewidth=.5,label='Sunward cone')
top.plot(centers,transverse,'s--',ms=4.4,color=PURPLE,markerfacecolor='white',markeredgewidth=1.2,label='Transverse band')
top.set_ylabel('Residual change (pp)')
top.set_ylim(-.086,.084)
top.set_yticks([-.06,-.03,0,.03,.06])
top.legend(loc='upper left',handlelength=2.2,ncol=2,borderaxespad=.48,columnspacing=1.2,handletextpad=.5)
panel(bottom,'(b)  Sunward minus transverse change')
bottom.fill_between(centers,profile.lower.to_numpy(),profile.upper.to_numpy(),lw=0,color='#C7E4ED',alpha=.83)
bottom.plot(centers,net,'o-',ms=4.6,color=TEAL,markeredgecolor='white',markeredgewidth=.45)
bottom.set_ylim(-.05,.15)
bottom.set_yticks([-.04,0,.04,.08,.12])
bottom.set_ylabel(r'$\Delta E_{\rm sun}$ (pp)')
bottom.set_xlabel('Time relative to disturbance arrival (h)')
figure.align_ylabels()
save(figure,'fig2_sunward_excess.pdf')
