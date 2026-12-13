"""目录：图 4 的两类观测约束。draw_intervals 显示数值与区间，draw 封装图件排版。
运行 python figures/fig04_transport.py build/figures，读取 results/validation 下两张统计表，生成 fig4_transport.pdf。
"""
import json
from matplotlib.ticker import NullLocator
import numpy as np
from style import BLUE,ORANGE,TEAL,PURPLE,GRAY,INK,RESULTS,panel,plt,save

def draw_intervals(axis,labels,records,colors,markers,key):
    """输入单个坐标轴、行标签、归档统计字典列表、配色和标记、值的键名，输出为图上成对的点与区间。"""
    count=len(labels)
    axis.axvline(0,color=GRAY,lw=1,ls='--',zorder=1)
    for row,item in enumerate(records):
        y=count-1-row
        if row%2==0:
            axis.axhspan(y-.5,y+.5,color='#F1F5F8',zorder=-3)
        lower,upper=item['ci95']
        value=item[key]
        axis.errorbar(value,y,xerr=[[value-lower],[upper-value]],color=colors[row],fmt=markers[row],
                      ms=5.6,capsize=3.4,lw=1.5,capthick=1.15,zorder=4)
    axis.set_yticks(np.arange(count)[::-1],labels)
    axis.set_ylim(-.5,count-.5)
    axis.tick_params(axis='y',which='both',length=0,pad=6)
    axis.yaxis.set_minor_locator(NullLocator())

def draw():
    """从冻结的观测结果读取绘图数据。输入路径与输出目录由 style 设置，返回值为空。"""
    snapshot=RESULTS/'validation'
    shocks=json.loads((snapshot/'validation.json').read_text())['shocks']['correlations']
    projection=json.loads((snapshot/'transport.json').read_text())['sectors']
    figure,(top,bottom)=plt.subplots(2,1,figsize=(6.55,5.20),gridspec_kw={'height_ratios':[6,5],'hspace':.58})
    panel(top,'(a)  Shock properties')
    keys=['speed','alfven_mach','field_ratio','density_ratio','tilt','obliquity']
    labels=['Shock speed','Alfvén Mach number','Field compression','Density compression',
            'Normal tilt','Obliquity']
    draw_intervals(top,labels,[shocks[k] for k in keys],[BLUE]*4+[PURPLE]*2,['o']*4+['s']*2,'rho')
    top.set_xlim(-.4,.65)
    top.set_xticks([-.4,-.2,0,.2,.4,.6])
    top.set_xlabel(r'Spearman correlation with the paired contrast')
    panel(bottom,'(b)  Contributions to the measured contrast')
    keys=['measured','fitted','parallel','perpendicular','residual']
    labels=['Observed','Fitted dipole','Field-parallel','Field-perpendicular','Residual']
    draw_intervals(bottom,labels,[projection[k] for k in keys],[INK,BLUE,ORANGE,TEAL,GRAY],['D','o','s','s','o'],'value')
    bottom.axhline(3.5,color='#B8C6D1',lw=.65)
    bottom.set_xlim(-.02,.12)
    bottom.set_xticks([-.02,0,.02,.04,.06,.08,.10,.12])
    bottom.set_xlabel('Event minus reference (pp)')
    save(figure,'fig4_transport.pdf')

if __name__=='__main__':
    draw()
