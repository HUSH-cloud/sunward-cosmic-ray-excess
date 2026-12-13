"""目录：图 1 的日地几何和示意路径，无观测数据输入。
draw_solar_system 画太阳、激波和视场。ray_segment 独立构造箭杆与实心尖端。
运行 python figures/fig01_geometry.py build/figures，生成 fig1_concept.pdf。
"""
import numpy as np
from style import BLUE, PURPLE, GRAY, INK, TEAL, plt, save
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.path import Path as DrawingPath
from matplotlib.patches import Arc, Circle, PathPatch, Polygon, Wedge

def ray_segment(axis,start,stop):
    """输入绘图区、起点和终点坐标 (2,)。画不随虚线截断的矢量箭头，返回值为空。"""
    origin=np.array(start)
    tip=np.array(stop)
    direction=(tip-origin)/np.linalg.norm(tip-origin)
    normal=np.array([-direction[1],direction[0]])
    base=tip-.108*direction
    # 白边只衬托箭杆穿过扇区边界的位置，避免蓝线叠在蓝线上。
    for width,color in [(3.3,'white'),(1.68,TEAL)]:
        axis.plot([origin[0],base[0]],[origin[1],base[1]],lw=width,color=color,
                  solid_capstyle='butt',zorder=9 if color=='white' else 10)
    axis.add_patch(Polygon([tip,base+.041*normal,base-.041*normal],closed=True,
                           fc=TEAL,ec=TEAL,lw=.28,joinstyle='miter',zorder=11))

def draw_solar_system(ax):
    """在等比例坐标轴 ax 上绘制太阳、趋近地球的扰动和观测角。返回值为空。

    位置和半径是示意图坐标。角度是正文定义的真实角度，宇宙线箭头表示来向。
    """
    sun_x, earth_x, center_y = 0.70, 3.86, 0.78
    ax.set(xlim=(0, 4.60), ylim=(-0.08, 1.86), aspect="equal")
    ax.axis("off")

    # 第一步：以地球为顶点绘制视场。相对纸面向左的方向就是朝日方向。
    earth_center = (earth_x, center_y)
    viewing_bands = [
        (135, 225, "#ddedf6", BLUE, "-"),
        (60, 120, "#eae8f3", PURPLE, "-"),
        (240, 300, "#eae8f3", PURPLE, "-"),
        (-45, 45, "#f2f3f3", "#78838a", (0, (3, 2))),
    ]
    for start, end, fill, edge, line_style in viewing_bands:
        ax.add_patch(Wedge(earth_center, .55, start, end, facecolor=fill,
                           edgecolor=edge, lw=.85, ls=line_style, zorder=1))

    # 第二步：太阳的色层、日面纹理与日珥均为矢量图形。
    solar_scale = 1.72  # 示意图中的日面直径约为地球的三倍。
    for radius, color in [(.36, "#fff8e9"), (.335, "#fff0cf"), (.294, "#ffe1a6")]:
        ax.add_patch(Circle((sun_x, center_y), solar_scale * radius, fc=color, ec="none"))
    for rotation, width, height in [(27, .12, .09), (123, .09, .047), (285, .15, .055)]:
        angle = np.deg2rad(rotation)
        arc = np.linspace(0, np.pi, 60)
        tangent = solar_scale * width * np.cos(arc)
        radial = solar_scale * (.248 + height * np.sin(arc))
        x = sun_x + radial * np.cos(angle) - tangent * np.sin(angle)
        y = center_y + radial * np.sin(angle) + tangent * np.cos(angle)
        ax.plot(x, y, color="#e7a13b", lw=.82)
    sun_radius = solar_scale * .26
    sun_colors = LinearSegmentedColormap.from_list("solar_disk", ["#d87e16", "#f9b537", "#ffda77"])
    for fraction in np.linspace(0, 1, 68):
        radius = sun_radius * (1 - .83 * fraction)
        ax.add_patch(Circle((sun_x - solar_scale * .058 * fraction, center_y + solar_scale * .055 * fraction),
                            radius, fc=sun_colors(fraction), ec="none", zorder=3))
    # 固定的细弧与日斑让太阳在印刷尺寸下仍可辨认，不代表某一天的观测。
    solar_marks = [
        (-.13,.06,.13,.055,25,30,148), (-.03,.10,.18,.065,27,35,138),
        (.09,.13,.11,.060,-13,230,315), (.10,-.09,.19,.085,30,207,321),
        (.045,-.145,.12,.055,23,222,314), (-.11,-.09,.10,.04,-18,35,135),
        (-.16,-.015,.06,.04,35,26,125), (.03,.005,.13,.05,18,52,133),
    ]
    for x, y, width, height, tilt, start, end in solar_marks:
        ax.add_patch(Arc((sun_x + solar_scale * x, center_y + solar_scale * y), solar_scale * width, solar_scale * height, angle=tilt,
                         theta1=start, theta2=end, lw=.46, color="#e6a03e", zorder=4))
    for x, y, spot_size in [(-.105,.054,.012), (-.076,.070,.006), (.104,-.072,.008)]:
        ax.add_patch(Circle((sun_x+solar_scale*x, center_y+solar_scale*y), solar_scale*spot_size, fc="#c78c3c", ec="none", zorder=4))

    # 第三步：一组向外鼓起的弧线勾出抛射物的弯月状前缘。
    angle = np.linspace(-np.pi / 2, np.pi / 2, 121)
    y = center_y + .51 * np.sin(angle)
    arch = np.cos(angle)
    inner = 1.52 + .49 * arch
    nose = 1.52 + 1.00 * arch
    # 浅底色标出抛射物所在区域。弧形纹理仅帮助辨认其外形。
    envelope = [(sun_x+.43, center_y+.09), (1.26, center_y+.12),
                (1.39, center_y+.34), (1.52, center_y+.51)]
    envelope.extend(zip(nose[-2::-1], y[-2::-1]))
    envelope.extend([(1.39, center_y-.34), (1.26, center_y-.12), (sun_x+.43, center_y-.09)])
    path_codes = ([DrawingPath.MOVETO] + [DrawingPath.CURVE4] * 3
                  + [DrawingPath.LINETO] * (len(nose) - 1) + [DrawingPath.CURVE4] * 3)
    ax.add_patch(PathPatch(DrawingPath(envelope, path_codes), fc="#fff5e9", ec="none", zorder=.9))
    ax.fill_betweenx(y, inner, nose, color="#fcdfc2", zorder=1)
    for fraction, color in [(0, "#efbd91"), (.24, "#ecb07c"), (.49, "#e9a46f"), (.75, "#df8d57")]:
        ax.plot(inner + (nose - inner) * fraction, y, color=color, lw=.60)
    ax.plot(nose, y, color="#a94827", lw=1.5, solid_capstyle="round")
    for sign in [-1, 1]:
        vertices = [(sun_x + .43, center_y + sign * .09),
                    (1.26, center_y + sign * .12), (1.39, center_y + sign * .34),
                    (1.52, center_y + sign * .51)]
        path = DrawingPath(vertices, [DrawingPath.MOVETO] + [DrawingPath.CURVE4] * 3)
        ax.add_patch(PathPatch(path, fill=False, ec="#e3b58e", lw=.70))
    # 快速抛射可驱动前方激波。蓝色箭头画一条文献提出的可能反射路径。
    shock_x = 1.59 + 1.12 * arch
    shock_y = center_y + .60 * np.sin(angle)
    ax.plot(shock_x, shock_y, color="#a94827", lw=1.45)
    ax.annotate("Shock", xy=(2.53, .45), xytext=(2.83, .30),
                fontsize=8.5, color="#994325", ha="center",
                arrowprops=dict(arrowstyle="-", color="#994325", lw=.62))
    ax.annotate("", xy=(2.40, .73), xytext=(1.70, .73),
                arrowprops=dict(arrowstyle="-|>", lw=1.05, color="#ac492d", mutation_scale=9))

    # 地球仍在激波上游。箭头表示运动方向，不表示从太阳发射或逐粒子实测。
    impact_angle = .42
    impact_x = 1.59 + 1.12 * np.cos(impact_angle)
    impact_y = center_y + .60 * np.sin(impact_angle)
    ray_segment(ax,(3.27,1.59),(impact_x,impact_y))
    ray_segment(ax,(impact_x,impact_y),(earth_x-.181,center_y+.035))
    ax.plot(impact_x,impact_y,'o',ms=3.1,color=TEAL,zorder=12)
    ax.text(3.30,1.63,"Galactic cosmic ray",color=TEAL,ha="center",va="bottom",fontsize=8.8)
    ax.annotate("Possible reflection",xy=(impact_x-.024,impact_y+.045),
                xytext=(2.13,1.445),ha="center",va="bottom",fontsize=8.3,color=TEAL,
                arrowprops=dict(arrowstyle="-",color=TEAL,lw=.73))
    
    # 第五步：小地球的海洋、欧非大陆轮廓与薄大气。地球朝太阳一侧受光。
    radius = .151
    ax.add_patch(Circle(earth_center, radius + .017, fc="#cce3ee", ec="white", lw=.45, zorder=5))
    ocean = LinearSegmentedColormap.from_list("ocean", ["#204866", "#397a9c", "#84bbc8"])
    for fraction in np.linspace(0, 1, 52):
        ax.add_patch(Circle((earth_x - .046 * fraction, center_y + .026 * fraction),
                            radius * (1 - .82 * fraction), fc=ocean(fraction), ec="none", zorder=6))
    coastlines = [
        [(-.80,.15),(-.66,.37),(-.43,.45),(-.26,.39),(-.11,.45),(.03,.35),
         (.10,.17),(.26,.07),(.45,.11),(.27,-.13),(.13,-.29),(.12,-.50),
         (-.07,-.79),(-.23,-.63),(-.33,-.33),(-.34,-.13),(-.58,-.10),(-.72,-.02)],
        [(-.66,.50),(-.52,.64),(-.28,.60),(-.38,.76),(-.21,.89),(-.12,.75),
         (-.12,.63),(.04,.72),(.14,.86),(.38,.83),(.63,.65),(.83,.39),
         (.79,.24),(.64,.27),(.55,.06),(.45,.27),(.29,.35),(.36,.19),
         (.26,.14),(.11,.34),(-.06,.46),(-.16,.39),(-.33,.53),(-.43,.46)],
    ]
    for coast in coastlines:
        vertices = np.asarray(coast) * radius + np.asarray(earth_center)
        ax.add_patch(Polygon(vertices, closed=True, fc="#a2bb91", ec="#759c85", lw=.23, zorder=7))
    ax.add_patch(Circle(earth_center, radius, fc="none", ec="#367089", lw=.45, zorder=8))
    for x, label in [(sun_x, "Sun"), (2.06, "Coronal mass ejection"), (earth_x, "Earth")]:
        ax.text(x, .075, label, ha="center", va="center", fontsize=8.9, color=INK)


if __name__=='__main__':
    figure=plt.figure(figsize=(5.0,2.37))
    scene=figure.add_axes([.02,.135,.96,.847])
    draw_solar_system(scene)
    lines=[Line2D([],[],color=BLUE,lw=1.45),Line2D([],[],color=PURPLE,lw=1.45),
           Line2D([],[],color=GRAY,lw=1.45,ls='--')]
    figure.legend(lines,['Sunward  0–45°','Transverse  60–120°','Antisunward  135–180°'],
                  loc='lower center',bbox_to_anchor=(.5,.008),ncol=3,handlelength=1.6,
                  columnspacing=1.35,handletextpad=.45,fontsize=8.1)
    save(figure,'fig1_concept.pdf')
