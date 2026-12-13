"""目录：论文图件共用样式、输入和输出。各绘图脚本直接导入本模块。
setup 设置印刷字号与字体嵌入。panel 在子图上方左对齐编号。save 保存矢量 PDF。
运行 python figures/figNN_name.py build/figures，指定的目录不存在时自动建立。
"""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

RESULTS = Path(__file__).resolve().parents[1] / 'results'
BLUE = '#206CA6'
ORANGE = '#CE551C'
PURPLE = '#7663AB'
TEAL = '#086278'
INK = '#172B3B'
GRAY = '#667987'

def setup():
    """输入无。设置所有面板的统一样式，返回值为空。"""
    plt.rcParams.update({
        'font.family':'serif','font.serif':['Times New Roman','Times','STIXGeneral'],
        'font.size':10.6,'mathtext.fontset':'stix','pdf.fonttype':42,'ps.fonttype':42,
        'axes.labelsize':11.2,'axes.linewidth':.96,'axes.edgecolor':INK,
        'axes.labelcolor':INK,'text.color':INK,'xtick.color':INK,'ytick.color':INK,
        'xtick.labelsize':10,'ytick.labelsize':10,'xtick.top':True,'ytick.right':True,
        'xtick.direction':'in','ytick.direction':'in','xtick.major.size':4,'ytick.major.size':4,
        'xtick.minor.size':2,'ytick.minor.size':2,'xtick.major.width':.95,'ytick.major.width':.95,
        'legend.frameon':False,'legend.fontsize':10,'lines.linewidth':1.55,
        'savefig.bbox':'tight','savefig.pad_inches':.055})
setup()

def panel(axis,label):
    """输入单个坐标轴及面板标题。添加面板编号，不返回数值。"""
    axis.set_title(label,loc='left',fontsize=11.4,fontweight='bold',pad=6)
    axis.xaxis.set_minor_locator(AutoMinorLocator(2))
    axis.yaxis.set_minor_locator(AutoMinorLocator(2))

def save(figure,filename):
    """输入 Matplotlib 图与文件名。写入选择的输出目录并关闭画布。"""
    target=Path(sys.argv[1]) if len(sys.argv)>1 else Path('build/figures')
    target.mkdir(exist_ok=True,parents=True)
    figure.savefig(target/filename,metadata={'CreationDate':None,'ModDate':None,'Creator':'Matplotlib'})
    plt.close(figure)
