"""目录：图 4 检查历史记录、测量截止时刻、仪器和方向定义。
interval_rows 在指定坐标轴绘制估计值与区间，draw 读取归档后生成两个面板。
运行 python figures/fig04_controls.py build/figures，输出 fig4_controls.pdf。
"""
import json
import pandas as pd
from matplotlib.ticker import NullLocator
from style import RESULTS, BLUE, TEAL, ORANGE, PURPLE, GRAY, plt, panel, save

def interval_rows(axis, rows, baseline, breaks):
    """输入坐标轴、各行的标签与统计量列表、基准值和分组边界行号。绘制点和区间，无返回值。"""
    axis.axvline(baseline, color=GRAY, lw=1, ls='--')
    labels = []
    for row, (label, record, color, marker) in enumerate(rows):
        labels.append(label)
        low, high = record['ci95']
        center = record['value']
        assert low <= center <= high, '估计值超出图示范围'
        if row % 2 == 0:
            axis.axhspan(row-.5,row+.5,color='#F1F5F8',zorder=-3)
        axis.errorbar(center,row,xerr=[[center-low],[high-center]],color=color,fmt=marker,
                      ms=5.6,capsize=3.4,lw=1.55,capthick=1.15)
    for boundary in breaks:
        axis.axhline(boundary-.5, color='#BACCD7',lw=.8)
    axis.set_yticks(range(len(rows)), labels)
    axis.set_ylim(len(rows)-.5,-.5)
    axis.tick_params(axis='y', which='both', length=0, pad=6)
    axis.yaxis.set_minor_locator(NullLocator())

def draw():
    """无参数。输入为冻结的表格，输出图 4 到命令行指定的目录，无返回值。"""
    checks = json.loads((RESULTS/'validation/validation.json').read_text())
    station = checks['stations']
    shocks = checks['shocks']
    figure,(top,bottom) = plt.subplots(2,1,figsize=(6.65,5.38),gridspec_kw={'hspace':.54})
    panel(top,'(a)  Paired six-hour excess')
    rows = [
        ('Nagoya, 1980–2000',checks['history']['final'],PURPLE,'D'),
        ('Earlier crossing',shocks['E_sun'],BLUE,'o'),
        ('1 h earlier',shocks['gap1'],BLUE,'o'),
        ('48 h earlier',shocks['gap48'],BLUE,'o'),
        ('Matched channels',station['identical']['variant'],TEAL,'s'),
        ('Matched, no Brazil',station['identical_no_brazil']['variant'],TEAL,'s')]
    interval_rows(top,rows,0,[1,4])
    top.set_xlim(-.04,.15)
    top.set_xticks([-.03,0,.03,.06,.09,.12,.15])
    top.set_xlabel('Event minus reference (pp)')
    panel(bottom,'(b)  Direction axis and sector boundaries')
    axes = pd.read_csv(RESULTS/'axis_scores.csv').set_index('axis')
    variants = json.loads((RESULTS/'sunward_muon_contrast_results.json').read_text())['cone_variants']['icme']
    rows = []
    for key,label in [('sun','Sun axis'),('field','Field axis')]:
        estimate = axes.loc[key]
        rows.append((label, dict(value=estimate.value,ci95=[estimate.lower,estimate.upper]),BLUE,'o'))
    for key,label in [('E_sun','45° / 60–120°'),('E_sun_cone30','30° / 60–120°'),
                      ('E_sun_cone60','60° / 75–120°'),('E_sun_band75to105','45° / 75–105°')]:
        rows.append((label,variants[key]['near_0to6h'],TEAL,'s'))
    interval_rows(bottom,rows,.5,[2])
    bottom.set_xlim(.47,.77)
    bottom.set_xticks([.50,.55,.60,.65,.70,.75])
    bottom.set_xlabel('Mean near-arrival ROC AUC')
    save(figure,'fig4_controls.pdf')

if __name__=='__main__':
    draw()
