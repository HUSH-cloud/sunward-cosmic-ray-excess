"""目录：图 5 比较两组激波的秩相关和偶极分解。
draw_intervals 绘制逐行区间。draw 读取 validation 目录的统计结果并保存图件。
运行 python figures/fig05_transport.py build/figures，输出 fig5_transport.pdf。
"""
import json
from matplotlib.ticker import NullLocator
import numpy as np
from style import BLUE, ORANGE, TEAL, PURPLE, GRAY, INK, RESULTS, panel, plt, save

def draw_intervals(axis, labels, rows):
    """输入坐标轴、行标签和统计量列表。叠画相同参数的两组估计与区间，返回值为空。"""
    axis.axvline(0,color=GRAY,lw=1,ls='--',zorder=1)
    for row in range(len(labels)):
        if row%2==0:
            axis.axhspan(row-.5,row+.5,color='#F1F5F8',zorder=-3)
    for y, record, color, marker, label in rows:
        low,high=record['ci95']
        value=record['rho'] if 'rho' in record else record['value']
        axis.errorbar(value,y,xerr=[[value-low],[high-value]],color=color,fmt=marker,
                      mfc='white' if marker=='s' else color,ms=5.1,capsize=2.6,lw=1.4,
                      capthick=1.1,zorder=4,label=label)
    axis.set_yticks(range(len(labels)),labels)
    axis.set_ylim(len(labels)-.5,-.5)
    axis.tick_params(axis='y',which='both',length=0,pad=6)
    axis.yaxis.set_minor_locator(NullLocator())

def draw():
    """无参数。读取分块统计，输出图 5 到命令行指定目录，无返回值。"""
    snapshot=RESULTS/'validation'
    shocks=json.loads((snapshot/'validation.json').read_text())['shocks']['correlations']
    transport=json.loads((snapshot/'transport.json').read_text())
    projection=transport['sectors']
    figure,(top,bottom)=plt.subplots(2,1,figsize=(6.7,5.65),gridspec_kw={'height_ratios':[7,5],'hspace':.55})
    panel(top,'(a)  Shock properties')
    keys=['speed','alfven_mach','field_ratio','density_ratio','tilt','obliquity','projected_speed']
    labels=['Shock speed','Alfvén Mach number','Field compression','Density compression',
            'Normal tilt','Obliquity',r'Projected speed $V_s\,\cos\theta_{Bn}$']
    rows=[]
    for row,key in enumerate(keys):
        if key in ['speed','projected_speed']:
            rows.append((row-.18,transport['matched'][key],BLUE,'o','Matched (56)' if row==0 else None))
            rows.append((row+.18,transport['additional'][key],ORANGE,'s','Additional (114)' if row==0 else None))
        else:
            rows.append((row,shocks[key],BLUE,'o',None))
    draw_intervals(top,labels,rows)
    top.axhline(5.5,color='#BACCD7',lw=.8)
    handles,names=top.get_legend_handles_labels()
    top.legend([entry.lines[0] for entry in handles],names,loc='center right',bbox_to_anchor=(1,.41),
               fontsize=9.4,handlelength=1.1,handletextpad=.4)
    top.set_xlim(-.4,.70)
    top.set_xticks([-.4,-.2,0,.2,.4,.6])
    top.set_xlabel('Spearman correlation with the paired excess')
    panel(bottom,'(b)  Dipole decomposition')
    keys=['measured','fitted','residual','parallel','perpendicular']
    labels=['Observed','Fitted dipole','Residual','Field-parallel','Field-perpendicular']
    colors=[INK,BLUE,GRAY,PURPLE,TEAL]
    markers=['D','o','o','s','s']
    rows=[(row,projection[key],colors[row],markers[row],None) for row,key in enumerate(keys)]
    draw_intervals(bottom,labels,rows)
    for boundary in [.5,2.5]:
        bottom.axhline(boundary,color='#BACCD7',lw=.8)
    bottom.set_xlim(-.02,.12)
    bottom.set_xticks([-.02,0,.02,.04,.06,.08,.10,.12])
    bottom.set_xlabel('Event minus reference (pp)')
    save(figure,'fig5_transport.pdf')

if __name__=='__main__':
    draw()
