"""目录：图 7 对比加入五个缪子量前后的逐小时预报。
window_panels 绘制固定时长实验的区分度和获警比例差。
lead_panel 显示滚动阈值、不同最低提前量的增量。
calibration_panel 显示原始概率分箱及观测频率的区间。
运行 python figures/fig07_forecast.py build/figures，输出 fig7_forecast.pdf。
"""
import json
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator
from style import BLUE, ORANGE, GRAY, TEAL, RESULTS, plt, panel, save


def interval(axis, row, estimate, marker, color, scale=1, label=None):
    """输入坐标轴、行位置、估计与上下限、点形、颜色、缩放因子和图例。绘制横向区间，无返回值。"""
    low, high = np.array(estimate['ci95'])*scale
    center = estimate['value']*scale
    assert low <= center <= high, '区间未覆盖绘制点，请复查输入'
    axis.errorbar(center, row, xerr=[[center-low],[high-center]], fmt=marker,
                  mfc='white' if marker=='s' else color, color=color, ms=5, lw=1.35,
                  capsize=2.6, label=label)


def window_panels(left, right):
    """输入上排两坐标轴。绘制 2017–2025 年四个窗口的 AUC 和覆盖率增量，无返回值。"""
    windows = json.loads((RESULTS/'short_lead_forecast_icme_strict.json').read_text())['by_config']
    common = json.loads((RESULTS/'forecast/forecast_sensitivity.json').read_text())['common']
    panel(left,'(a)  Hourly discrimination')
    panel(right,'(b)  Event coverage')
    for axis in [left,right]:
        axis.axvline(0,color=GRAY,lw=1,ls='--')
        for row in [1,3]:
            axis.axhspan(row-.5,row+.5,color='#F2F6F8',zorder=-2)
        axis.set_ylim(-.5,3.5)
        axis.yaxis.set_minor_locator(NullLocator())
    times = []
    sizes = []
    for row,lead in enumerate([0,6,12,24]):
        scores = windows[f'L{lead}_W12']
        key = 'full + muon_selected - full'
        interval(left,3-row,scores['auc_diff'][key],'o',BLUE)
        interval(right,3-row+.16,scores['hit_window_diff'][key],'D',ORANGE,100,
                 'All eligible' if row==0 else None)
        same = common[str(lead)]
        assert same['n']==88, '须为同一组 88 次到达'
        interval(right,3-row-.16,same['coverage_gain'],'s',TEAL,100,
                 'Same 88' if row==0 else None)
        times.append(f'{lead}–{lead+12}')
        sizes.append(str(scores['n_events_window']))
    left.set_yticks([3,2,1,0],times)
    right.set_yticks([3,2,1,0],times)
    for row,size in enumerate(sizes):
        right.text(.954,(3.5-row)/4,'n = '+size,ha='right',va='center',fontsize=9,
                   color=ORANGE,transform=right.transAxes)
    left.set(xlim=(-.018,.082),xticks=[0,.02,.04,.06,.08],xlabel='Change in ROC AUC',
             ylabel='Forecast window (h)')
    right.set(xlim=(-9,36),xticks=[-5,0,5,10,15,20,25,30,35],xlabel='Coverage gain (pp)')
    handles,names=right.get_legend_handles_labels()
    right.legend([h.lines[0] for h in handles],names,loc='upper center',bbox_to_anchor=(.5,-.23),
                 handlelength=1,handletextpad=.4,ncol=2,columnspacing=1.3,fontsize=9.4)


def lead_panel(axis):
    """输入左下坐标轴。统计 1–12 小时的告警状态，显示逐点与同时置信带，无返回值。"""
    panel(axis,'(c)  Active alerts')
    leads = pd.read_csv(RESULTS/'forecast/lead_profile.csv')
    curve = leads[(leads.percentile==80)&(leads.kind=='active')]
    hours = curve.minimum_hours.to_numpy()
    assert np.array_equal(hours,np.arange(1,13)), '最低提前量必须从 1 到 12 小时'
    bands = [('simultaneous_low','simultaneous_high','#DFECF3','Simultaneous'),
             ('lower','upper','#93C8D6','Pointwise')]
    handles = []
    for low,high,color,label in bands:
        axis.fill_between(hours,100*curve[low].to_numpy(),100*curve[high].to_numpy(),color=color,lw=0)
        handles.append(Patch(facecolor=color,label=label))
    axis.axhline(0,color=GRAY,lw=1,ls='--')
    axis.plot(hours,100*curve.change,'o-',color=TEAL,ms=4.6,mec='white',mew=.5)
    axis.set(xlim=(.65,12.35),ylim=(-10,30),xticks=[1,3,6,9,12],yticks=[-10,0,10,20,30],
             xlabel='Minimum lead (h)',ylabel='Coverage gain (pp)')
    axis.xaxis.set_minor_locator(NullLocator())
    axis.legend(handles=handles[::-1],loc='lower left',ncol=2,handlelength=1,
                handletextpad=.4,columnspacing=.9,borderaxespad=.3,fontsize=9.1)


def calibration_panel(axis):
    """输入右下坐标轴。绘制分箱平均预报概率与实际发生频率，纵向区间按时间块重抽，无返回值。"""
    panel(axis,'(d)  Probability calibration')
    curve = pd.read_csv(RESULTS/'forecast/reliability.csv')
    axis.plot([0,15],[0,15],color=GRAY,ls='--',lw=1.1)
    for key,color,shape,label in [('baseline',BLUE,'o','Baseline'),('muons',ORANGE,'D','With muons')]:
        part = curve[curve.model==key]
        assert part.n.sum()==56781 and part.positive.sum()==1140, '分箱应覆盖全部检验小时'
        observed = part.observed.to_numpy()*100
        errors = [observed-part.lower.to_numpy()*100,part.upper.to_numpy()*100-observed]
        axis.errorbar(part.predicted*100,observed,yerr=errors,fmt=shape+'-',ms=5.4 if key=='baseline' else 4,
                      color=color,mfc='white' if key=='baseline' else color,lw=1.4,elinewidth=1,
                      capsize=2.1,label=label)
    ticks=[0,3,6,9,12,15]
    axis.set(xlim=(-.45,15.6),ylim=(-.5,15.8),xticks=ticks,yticks=ticks,
             xlabel='Mean forecast probability (%)',ylabel='Observed frequency (%)')
    handles,names=axis.get_legend_handles_labels()
    axis.legend([h.lines[0] for h in handles],names,loc='upper left',handlelength=1.6,
                borderaxespad=.4,handletextpad=.5,fontsize=9.6)


if __name__=='__main__':
    figure,grid = plt.subplots(2,2,figsize=(7.65,6.35),gridspec_kw={'wspace':.32,'hspace':.63})
    window_panels(grid[0,0],grid[0,1])
    lead_panel(grid[1,0])
    calibration_panel(grid[1,1])
    save(figure,'fig7_forecast.pdf')
