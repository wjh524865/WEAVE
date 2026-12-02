"""Reflow the supplied experimental figures at VLDB column widths.

Reuse level: structural layout adaptation. All source observations and
accounting definitions are retained; no experiment or data writeback occurs.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/weave-layout-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LinearSegmentedColormap, Normalize
from matplotlib.backends.backend_pdf import PdfFile, RendererPdf
from matplotlib.collections import LineCollection
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import PercentFormatter
from matplotlib.transforms import Bbox
import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / 'results/paper/03_tradeoffs/data'
ASSETS = HERE.parents[1] / 'results/reproduced/03_tradeoffs/figures'
QA = ASSETS.parent / 'qa'
from .audit_panel_alignment import require_matplotlib_panel_alignment
from . import data52 as S52
from . import data53 as S53


DOUBLE, SINGLE = 7.0, 3.333333
DISPLAY_SINGLE_PT, DISPLAY_DOUBLE_PT = 241.14749 / 1.00375, 506.295 / 1.00375
# Successive author-requested increases: 1.5x, followed by another 1.2x.
HEIGHT_MULTIPLIER = 1.5 * 1.2
BASE_PANEL_PT = 29.613478067475544 * HEIGHT_MULTIPLIER
# Preserve the accepted publication scale when font weights and titles change.
EXPORT_WIDTH_PT = (487.8267517089844, 243.32122802734375, 217.70310974121094,
                   222.1031036376953, 214.37498474121094, 229.5843505859375,
                   504.0, 504.0)
REFERENCE_SCALE = DISPLAY_DOUBLE_PT / EXPORT_WIDTH_PT[0]
# Author priority: all four Figure 7/8 titles fit one line, with a 2 pt margin.
# Arial-Bold PDF metrics make the longest title fit at 6.48 physical points.
PAIRED_FONT_RATIO = 6.48 / (7.5 * REFERENCE_SCALE)
BLUE, MID, LIGHT, PALE = '#4973A8', '#7F9DBF', '#AFC0D6', '#E7EDF4'
CREAM, PEACH, CORAL = '#FAEFD9', '#EDC0A0', '#DF8F79'
INK = '#282828'
METHODS = {
    'no_migration': ('No migration', LIGHT, 'o', '--'),
    'balance': ('Balance-only', BLUE, 's', '-.'),
    'cluster_simple_balance': ('Curve-cluster', PEACH, '^', ':'),
    'weave': ('Weave', CORAL, 'D', '-'),
}
COMP_COLORS = (LIGHT, CREAM, PEACH)
COMP_LABELS = ('User-phase GC', 'Migration copy', 'Migration GC')
BINS = ['C' + str(i) for i in range(1, 11)]
plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 7.5, 'axes.labelsize': 7.5,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
    'axes.spines.top': True, 'axes.spines.right': True, 'axes.linewidth': .65,
    'axes.edgecolor': INK, 'axes.labelweight': 'normal', 'axes.labelpad': .6,
    'axes.titlesize': 7.5, 'axes.titleweight': 'bold', 'axes.titlepad': 2,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'xtick.major.pad': .7, 'ytick.major.pad': .7,
    'lines.linewidth': 1.1, 'lines.markersize': 3,
    'legend.frameon': False, 'legend.handlelength': 1.7,
    'legend.labelspacing': .25, 'legend.borderaxespad': .2,
    'hatch.linewidth': .45,
    'pdf.fonttype': 42, 'svg.fonttype': 'none', 'savefig.facecolor': 'white',
    'mathtext.fontset': 'stix',
})


def grid(ax):
    ax.grid(axis='y', color='#D8D8D8', linewidth=.35, linestyle=(0,(4,4)), zorder=0)
    ax.set_axisbelow(True)


def figure_fonts(number):
    """Use Figure 1's scale, with the accepted one-line-title ratio for 7/8."""
    width = DISPLAY_DOUBLE_PT if number == 1 else DISPLAY_SINGLE_PT
    factor = REFERENCE_SCALE / (width / EXPORT_WIDTH_PT[number - 1])
    if number in (7, 8):
        factor *= PAIRED_FONT_RATIO
    def fs(size):
        return size * factor
    plt.rcParams.update({'font.size': fs(7.5), 'axes.labelsize': fs(7.5),
                         'axes.titlesize': fs(7.5), 'xtick.labelsize': fs(7),
                         'ytick.labelsize': fs(7), 'legend.fontsize': fs(6.5)})
    return fs


def subtitle(ax, label):
    ax.set_title(label, pad=2, fontsize=ax.xaxis.label.get_fontsize(), fontweight='bold')


def emphasize(legend):
    for text in legend.get_texts():
        if text.get_text() == 'Weave':
            text.set_fontweight('bold')


def vector_hatches(fig):
    """Bound diagonal strokes explicitly so PDF readers need no pattern clipping."""
    inverse = fig.transFigure.inverted()
    spacing = 5 * fig.dpi / 72
    for patch in fig.findobj(Patch):
        if not patch.get_hatch():
            continue
        patch.set_hatch(None)
        x0, y0, x1, y1 = patch.get_path().transformed(patch.get_transform()).get_extents().extents
        if x1 <= x0 or y1 <= y0:
            continue
        segments = []
        for offset in np.arange(y0 - x1 + spacing / 2, y1 - x0, spacing):
            start_x, end_x = max(x0, y0 - offset), min(x1, y1 - offset)
            if end_x > start_x:
                segments.append(inverse.transform([(start_x, start_x + offset),
                                                   (end_x, end_x + offset)]))
        strokes = LineCollection(segments, colors=INK, linewidths=.45,
                                 transform=fig.transFigure, zorder=30, clip_on=False)
        fig.add_artist(strokes)


def uniform_height(fig, name, exclude_axes=()):
    """Set coordinate frames in publication points; keep text at its own size."""
    # Use PDF glyph metrics for the crop and scale, including multiline labels.
    fig.set_dpi(72)
    metrics_file = PdfFile(io.BytesIO())
    metrics_file.newPage(*fig.get_size_inches())
    renderer = RendererPdf(metrics_file, 72, fig.get_figheight(), fig.get_figwidth())
    fig.draw(renderer)
    number = int(name[3:5]); axes = [a for a in fig.axes if a not in exclude_axes]
    wide_source = number in (7, 8)
    width_pt = EXPORT_WIDTH_PT[number - 1]
    scale = (DISPLAY_DOUBLE_PT if number == 1 else DISPLAY_SINGLE_PT) / width_pt
    point = 1 / (scale * fig.get_figheight() * 72)
    height = BASE_PANEL_PT * point
    bottom = min(a.get_position().y0 for a in axes)
    def place(ax, y, h=height):
        box = ax.get_position(); ax.set_position([box.x0, y, box.width, h])
    if number == 1:
        a, b, m, c = axes
        place(a, bottom); place(c, bottom)
        gap = 1.5 * HEIGHT_MULTIPLIER * point
        lower = (height - gap) / 3.3
        place(m, bottom, lower); place(b, bottom + lower + gap, (height-gap) * 2.3 / 3.3)
    elif number in (4, 5):
        gap = (20 if number == 4 else 4) * point
        columns = 2 if number == 4 else 1
        for i, ax in enumerate(axes):
            place(ax, bottom + height + gap if i < columns else bottom)
        for text in fig.texts:
            text.set_y(bottom - 15 * point if text.get_text().startswith('Lifespan') else bottom + height + gap / 2)
        for ax in exclude_axes:
            place(ax, bottom, 2 * height + gap)
    else:
        for ax in axes: place(ax, bottom)
    if fig.legends:
        legend = fig.legends[0]
        legend_height = legend.get_window_extent(renderer).height / fig.bbox.height
        top = max(a.get_position().y1 for a in axes)
        if number == 1:
            box = axes[0].get_position()
            legend.set_bbox_to_anchor((box.x0, top + 12 * point + legend_height, box.width, 0), transform=fig.transFigure)
            fig.draw(renderer); box = legend.get_window_extent(renderer).transformed(fig.transFigure.inverted())
            fig.legends[1].set_bbox_to_anchor(((axes[1].get_position().x0 + axes[-1].get_position().x1)/2, (box.y0+box.y1)/2), transform=fig.transFigure)
        else:
            legend.set_bbox_to_anchor((.59 if number == 2 else .57, top + (10 if number == 2 else 12) * point + legend_height), transform=fig.transFigure)
    fig.draw(renderer)
    tight = fig.get_tightbbox(renderer)
    right = DOUBLE if wide_source else tight.x1 + .025
    bounds = Bbox.from_extents(right - width_pt/72, tight.y0-.025, right, tight.y1+.025)
    assert tight.x0 >= bounds.x0 and tight.x1 <= bounds.x1, (name, 'horizontal crop')
    final_scale = (DISPLAY_DOUBLE_PT if number == 1 else DISPLAY_SINGLE_PT) / (bounds.width * 72)
    assert np.isclose(final_scale, scale, rtol=1e-6), (name, scale, final_scale)
    report = dict(base_panel_pt=BASE_PANEL_PT, display_scale=scale,
                  height_multiplier=HEIGHT_MULTIPLIER,
                  stacked_gap_pt=1.5 * HEIGHT_MULTIPLIER if number == 1 else 0,
                  frame_heights_pt=[a.get_position().height * fig.get_figheight() * 72 * scale for a in axes])
    (QA / (name + '.height.json')).write_text(json.dumps(report, indent=2)+'\n')
    metrics_file.finalize()
    metrics_file.close()
    return bounds


def export(fig, name, **options):
    crop = uniform_height(fig, name, options.get('exclude_axes', ()))
    fig.canvas.draw()
    vector_hatches(fig)
    require_matplotlib_panel_alignment(fig, json_out=QA / (name + '.alignment.json'),
                                      tolerance_pt=1.5, strict=True, **options)
    # Compact crop; glyph sizes are also checked at the assigned publication width.
    fig.savefig(ASSETS / f'{name}.pdf', bbox_inches=crop)
    fig.savefig(ASSETS / f'{name}.svg', bbox_inches=crop)
    fig.savefig(ASSETS / f'{name}.png', bbox_inches=crop, dpi=600)
    plt.close(fig)


def overall(raw, aligned):
    figure_fonts(1)
    fig = plt.figure(figsize=(DOUBLE, 1.40 * HEIGHT_MULTIPLIER))
    gs = fig.add_gridspec(2, 3, left=.073, right=.992, bottom=.22, top=.755,
                         hspace=.22, wspace=.37, height_ratios=[2.3, 1])
    a, b, m, c = (fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]),
                  fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[:, 2]))
    bar_methods=('no_migration','cluster_simple_balance','balance','weave')
    totals = {method:S52.aggregate(aligned, method, S52.MAIN_EPOCHS) for method in bar_methods}
    bottom = np.zeros(4)
    for key, color, label in zip(S52.COMPONENTS, COMP_COLORS, COMP_LABELS):
        values = np.array([float(totals[method][key] / totals[method]['host_write_tib'])
                           for method in bar_methods])
        bars=a.bar(range(4), values, bottom=bottom, color=color, width=.62,
                   edgecolor=INK, linewidth=.35, label=label, zorder=3)
        bars[-1].set_hatch('///');bars[-1].set_linewidth(.7)
        bottom += values
    a.set(ylim=(0, 4.2), yticks=[0, 1, 2], ylabel='Extra /\nuser writes')
    a.yaxis.label.set_fontsize(6)
    a.set_xticks(range(4), ['No\nmigration', 'Curve-\ncluster', 'Balance-\nonly', 'Weave'])
    component_legend = fig.legend(*a.get_legend_handles_labels(), loc='upper left', ncol=2,
               bbox_to_anchor=(a.get_position().x0,1.025,a.get_position().width,0),
               mode='expand', borderaxespad=0, borderpad=0,
               fontsize=6.5, handlelength=1.3, columnspacing=1.3)
    a.get_xticklabels()[-1].set_fontweight('bold')
    for i, value in enumerate(bottom):
        a.text(i, value+.045, f'{value:.3f}', ha='center', va='bottom', fontsize=5.5,
               fontweight='bold' if i==3 else 'normal')
    overall_reduction=100*(1-float(totals['weave']['extra_write_tib']/totals['balance']['extra_write_tib']))
    a.plot([2,2,3,3],[2.95,3.1,3.1,2.95],color=CORAL,linewidth=.8)
    a.text(2.5,3.35,f'−{overall_reduction:.2f}%',
           ha='center',va='bottom',fontsize=5.5,fontweight='bold')
    x = np.arange(1, 9)
    method_handles = []
    for method, (label, color, marker, linestyle) in METHODS.items():
        line, = b.plot(x, [float(aligned[method, e]['extra_write_tib']) for e in range(8)],
                       color=color, marker=marker, linestyle=linestyle, label=label, markersize=3,
                       linewidth=1.6 if method=='weave' else 1.0,
                       markeredgecolor=INK,markeredgewidth=.3,zorder=5 if method=='weave' else 3)
        method_handles.append(line)
        if method != 'no_migration':
            points = S52.cumulative_points(aligned, method)
            c.plot([p[0] for p in points], [float(p[2]) for p in points],
                   color=color, marker=marker, linestyle=linestyle, markersize=3,
                   linewidth=1.6 if method=='weave' else 1.0,markeredgecolor=INK,markeredgewidth=.3)
    steady_x=x[4:]
    steady_balance=[float(aligned['balance',e]['extra_write_tib']) for e in range(4,8)]
    steady_weave=[float(aligned['weave',e]['extra_write_tib']) for e in range(4,8)]
    steady_reduction=100*(1-sum(steady_weave)/sum(steady_balance))
    b.fill_between(steady_x,steady_weave,steady_balance,color=CORAL,alpha=.23,linewidth=0,zorder=1)
    b.text(5.7,165,f'−{steady_reduction:.2f}% vs Balance-only',ha='center',va='center',
           fontsize=6.2,linespacing=1.15,fontweight='bold')
    b.set(xlim=(.65, 8.35), ylim=(0, 560), yticks=[250, 500], ylabel='Extra\n(TiB)', xticks=x)
    b.yaxis.label.set_fontsize(6.5)
    b.tick_params(labelbottom=False)
    direct = np.array([float(aligned['weave', e]['migration_write_tib']) for e in range(8)])
    gc = np.array([float(aligned['weave', e]['migration_gc_write_tib']) for e in range(8)])
    m.bar(x, direct, color=COMP_COLORS[1], width=.58,edgecolor=INK,linewidth=.35,hatch='//')
    m.bar(x, gc, bottom=direct, color=COMP_COLORS[2], width=.58,edgecolor=INK,linewidth=.35)
    m.set(xlim=(.65, 8.35), ylim=(0, 140), yticks=[0, 120], xticks=x, xlabel='Replay cycle')
    m.set_ylabel('Mig.',fontsize=6.5,rotation=0,ha='right',va='center')
    c.axhline(0, color='#777777', linewidth=.6)
    c.axvline(8, color='#999999', linewidth=.6, linestyle=':')
    final_weave=float(S52.cumulative_points(aligned,'weave')[-1][2])
    c.plot([16,16.55,16.55,16],[0,0,final_weave,final_weave],
           color=CORAL,linewidth=.8)
    c.text(16.25,.25*final_weave,f'+{final_weave:.1f} TiB',
           ha='right',va='center',fontsize=6.5,fontweight='bold')
    c.set(xlim=(5.6, 17.25), ylim=(-170, 540), yticks=[0, 250, 500],
          xticks=[6, 8, 10, 12, 14, 16], xlabel='User write progress G', ylabel='Saved writes\n(TiB)')
    c.yaxis.label.set_fontsize(6)
    fig.canvas.draw()
    component_box = component_legend.get_window_extent().transformed(fig.transFigure.inverted())
    legend=fig.legend(method_handles, [p[0] for p in METHODS.values()], loc='center',
                      bbox_to_anchor=((b.get_position().x0+c.get_position().x1)/2,
                                      (component_box.y0+component_box.y1)/2),
                      ncol=4, columnspacing=.9,fontsize=6.5,handlelength=1.5)
    emphasize(legend)
    for ax in (a, b, m, c):
        grid(ax)
    a.get_ygridlines()[-1].set_visible(False)
    b.get_ygridlines()[0].set_visible(False)
    for ax, label in ((a, '(a) Overall write breakdown'), (b, '(b) Writes over time'), (c, '(c) Cumulative savings')):
        subtitle(ax, label)
    # The taller Figure 1 has room for a modest, local increase in all text.
    for text in fig.findobj(matplotlib.text.Text):
        text.set_fontsize(text.get_fontsize() * 1.1)
    export(fig, 'fig01-overall')


def role_dictionary(data):
    fs = figure_fonts(2)
    fig, ax = plt.subplots(figsize=(SINGLE, 1.04 * HEIGHT_MULTIPLIER))
    fig.subplots_adjust(left=.17, right=.995, bottom=.14, top=.76)
    values = np.zeros((4, 10))
    for i, role in enumerate(S53.ROLES):
        for component in data['dictionary'][role]['dictionary_components'].split('|'):
            values[i, S53.AGE_LABELS.index(component)] = 1
    values[-1] = np.nan
    cmap = ListedColormap([PALE, BLUE]);cmap.set_bad(CREAM)
    ax.imshow(np.ma.masked_invalid(values), cmap=cmap, vmin=0, vmax=1, aspect='auto')
    roles = (*S53.ROLES, 'Neutral')
    ax.set_yticks(range(4), [f"{r} ({data['dictionary'][r]['ssd_count']})" for r in roles])
    interval_labels=[]
    for label in S53.AGE_LABELS:
        if '-' in label:
            lo,hi=label.split('-')
            interval_labels.append(f'[{lo.removeprefix("0")},{hi.removeprefix("0")})')
        else:
            interval_labels.append(label)
    ax.set_xticks(range(10), interval_labels,fontsize=fs(5.5))
    ax.vlines(np.arange(.5, 9.5), -.5, 2.5, color='white', linewidth=.7)
    ax.hlines(np.arange(.5, 3.5), -.5, 9.5, color='white', linewidth=.7)
    ax.tick_params(length=0)
    member_y,member_x=np.where(np.nan_to_num(values)==1)
    ax.scatter(member_x,member_y,s=11,color='white',edgecolors='none',zorder=3)
    ax.text(4.5, 3, 'No predefined target components', ha='center', va='center', fontsize=fs(6.8))
    for j, label in enumerate(BINS):
        ax.annotate(label,xy=(j,1),xycoords=ax.get_xaxis_transform(),xytext=(0,2),
                    textcoords='offset points',fontsize=fs(6.5),ha='center',va='bottom')
    ax.annotate('Role (SSDs)',xy=(-.80,1),xycoords=ax.get_xaxis_transform(),xytext=(0,2),
                textcoords='offset points',fontsize=fs(6.2),ha='right',va='bottom')
    fig.legend(handles=[Patch(facecolor=BLUE,edgecolor=INK,linewidth=.4,label='Target components'),
                        Patch(facecolor=PALE,edgecolor=INK,linewidth=.4,label='Other components')],
               loc='upper center',bbox_to_anchor=(.59,1.06),ncol=2,fontsize=fs(6.5))
    export(fig, 'fig02-role-dictionary')


def role_waf(data):
    fs = figure_fonts(3)
    fig, ax = plt.subplots(figsize=(SINGLE, 1.25 * HEIGHT_MULTIPLIER))
    fig.subplots_adjust(left=.15, right=.99, bottom=.20, top=.94)
    rows = {row['role']: row for row in data['waf']};roles = (*S53.ROLES, 'Neutral', 'Cluster')
    values = [float(rows[r]['weave_waf']) for r in roles]
    bars = ax.bar(range(5), np.array(values)-1, bottom=1, width=.58, color=CORAL,edgecolor=INK,linewidth=.5,zorder=3,label='Weave')
    reference=float(rows['Cluster']['balance_mean_waf'])
    ref = ax.axhline(reference, color=BLUE, linestyle='--', label='Balance-only mean')
    ax.plot([3.5,3.5], [1,2.9], color='#999999', linestyle=':', linewidth=.6)
    ax.set(ylabel='WAF', ylim=(1, 3.65), yticks=[1, 2, 3])
    ax.set_xticks(range(5), ['R0', 'R1', 'R2', 'Neutral', 'All SSDs'])
    ax.tick_params(axis='x', length=0)
    legend=ax.legend([bars, ref], ['Weave', 'Balance-only mean'],loc='lower center',bbox_to_anchor=(.5,1.02),ncol=2,fontsize=fs(6.5))
    emphasize(legend)
    ax.annotate(f'{reference:.2f}',xy=(3.8,reference),xytext=(4.38,3.28),
                color=BLUE,ha='right',va='center',fontsize=fs(6.5),
                arrowprops=dict(arrowstyle='-',color=BLUE,linewidth=.6,shrinkA=1.5,shrinkB=0))
    for i, value in enumerate(values):
        ax.text(i, 1+(value-1)/2, f'{value:.2f}',ha='center',va='center',fontsize=fs(6))
    export(fig, 'fig03-role-waf')


def role_composition(data):
    fs = figure_fonts(4)
    fig, axes = plt.subplots(2, 2, figsize=(SINGLE, 2.05 * HEIGHT_MULTIPLIER), sharey=True)
    fig.subplots_adjust(left=.16, right=.99, bottom=.18, top=.93, wspace=.18, hspace=.55)
    handles = None
    for i, (ax, role) in enumerate(zip(axes.flat, (*S53.ROLES, 'Neutral'))):
        x = np.arange(10);width=.36
        before_bars = ax.bar(x-width/2, S53.vector(data['formation'][role, 'before']),
                            width=width, color=PALE,edgecolor=MID,linewidth=.3,zorder=2)
        f = ax.bar(x+width/2, S53.vector(data['formation'][role, 'after']), width=width,
                   color=CORAL,edgecolor=INK,linewidth=.3,hatch='///',zorder=3)
        line, = ax.plot(x, data['global'], color=BLUE,
                        linestyle='--', marker='o', markersize=2.2, linewidth=.9)
        handles = (line, before_bars, f)
        ax.set(ylim=(0, .75), yticks=[0, .2, .4], xlim=(-.7, 9.7))
        ax.set_xticks(x, [str(j) for j in range(1,11)])
        ax.tick_params(axis='x', labelsize=fs(6.5), pad=1.1)
        if role != 'Neutral':
            before = float(data['formation'][role, 'before']['role_component_fraction_pct'])
            after = float(data['formation'][role, 'after']['role_component_fraction_pct'])
            ax.text(.03,.98,rf'$C_d$: {before:.1f}% → {after:.1f}%',
                    transform=ax.transAxes,fontsize=fs(7),fontweight='bold',va='top')
        grid(ax)
        subtitle(ax, f"({chr(97+i)}) {role} ({data['dictionary'][role]['ssd_count']} SSDs)")
    fig.legend(handles,['Global workload','Before migration','After migration'],
               loc='upper center',ncol=3,fontsize=fs(6.5),handlelength=1.2,
               handletextpad=.4,columnspacing=.8,borderaxespad=0,borderpad=0)
    fig.text(.095,.55,'Component fraction',rotation=90,rotation_mode='anchor',
             ha='center',va='center',fontsize=fs(7.5))
    fig.text(.57,.075,'Lifespan component index (C1–C10)',ha='center',fontsize=fs(7.5))
    export(fig, 'fig04-role-composition')


def stability(data):
    fs = figure_fonts(5)
    fig, axes = plt.subplots(2,1,figsize=(SINGLE,1.50 * HEIGHT_MULTIPLIER),sharex=True)
    fig.subplots_adjust(left=.19,right=.85,bottom=.23,top=.94,hspace=.08)
    matrix = np.stack([S53.vector(row)*100 for row in data['cluster']], axis=0)
    cmap=LinearSegmentedColormap.from_list('user_palette',[BLUE,MID,LIGHT,PALE,CREAM,PEACH,CORAL])
    im = matplotlib.cm.ScalarMappable(norm=Normalize(0,35), cmap=cmap)
    for block,ax in enumerate(axes):
        ax.set(xlim=(-.5,9.5),ylim=(3.5,-.5))
        windows=data['cluster'][block*4:(block+1)*4]
        ax.set_yticks(range(4),[f"{int(float(r['wss_start']))}–{int(float(r['wss_end']))}" for r in windows], fontsize=fs(6))
        ax.set_xticks(range(10),BINS,fontsize=fs(6.5));ax.tick_params(which='both',length=0)
        for (i,j),value in np.ndenumerate(matrix[block*4:(block+1)*4]):
            ax.add_patch(Rectangle((j-.49,i-.49),.98,.98,facecolor=im.to_rgba(value),edgecolor='none',zorder=1))
            rgb=cmap(value/35)[:3]
            lightness=.2126*rgb[0]+.7152*rgb[1]+.0722*rgb[2]
            ax.text(j,i,f'{value:.1f}',ha='center',va='center',fontsize=fs(6.5),
                    color='white' if lightness<.57 else INK)
    axes[-1].set_xlabel('Lifespan component')
    fig.text(.075,.55,'Window',rotation=90,rotation_mode='anchor',ha='center',va='center')
    cbax=fig.add_axes([.88,.23,.025,.71]);cb=fig.colorbar(im,cax=cbax)
    cb.set_ticks([0,10,20,30]);cb.ax.set_title('%',fontsize=fs(7),pad=.5,fontweight='normal')
    cb.ax.tick_params(labelsize=fs(6.5));export(fig,'fig05-cluster-stability',exclude_axes=[cbax])
    figure_fonts(6)
    fig, ax = plt.subplots(figsize=(SINGLE, .90 * HEIGHT_MULTIPLIER))
    fig.subplots_adjust(left=.19, right=.985, bottom=.33, top=.94)
    for role, color, marker, linestyle in zip(S53.ROLES, ('#B85F46',CORAL,PEACH),
                                             ('o', 's', '^'), ('-','--','-.')):
        ax.plot([float(r['wss_end']) for r in data['windows']],
                [float(r[role+'_pct'])/100 for r in data['windows']], color=color, marker=marker,
                markeredgecolor=INK,markeredgewidth=.3,markersize=3.2,linewidth=1.3,
                linestyle=linestyle,label=role)
    ax.set(xlabel='Window end / write progress G', ylabel='Role\naffinity',
           xticks=[6,8,10,12,14,16],yticks=[.5,.75,1],ylim=(.5,1))
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,1.02));grid(ax);export(fig,'fig06-role-stability')


def table(name):
    with (SOURCE / name).open() as stream:
        return [{k: float(v) for k,v in r.items()} for r in csv.DictReader(stream)]


def paired_canvas(number):
    fs = figure_fonts(number)
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 1.48 * HEIGHT_MULTIPLIER))
    fig.subplots_adjust(left=.09, right=.995, bottom=.29, top=.82, wspace=.30)
    for ax in axes:
        ax.tick_params(axis='x', pad=2.2)
        ax.xaxis.labelpad = 3
        ax.yaxis.label.set_fontsize(fs(6.5))
        grid(ax)
    return fig, axes, fs


def tradeoffs():
    rows = sorted(table('eta-layout-lifetime.csv'), key=lambda r:r['eta'])
    fig, (a,b), fs = paired_canvas(7);x=np.arange(len(rows));width=.31
    business=np.array([r['business_gc_write_tib_per_window'] for r in rows])
    direct=np.array([r['migration_write_tib'] for r in rows]);gc=np.array([r['migration_gc_write_tib'] for r in rows])
    a.bar(x-width/2,business,width=width,color=COMP_COLORS[0],edgecolor=INK,linewidth=.4,label=COMP_LABELS[0])
    a.bar(x+width/2,direct,width=width,color=COMP_COLORS[1],edgecolor=INK,linewidth=.4,hatch='//',label=COMP_LABELS[1])
    a.bar(x+width/2,gc,bottom=direct,width=width,color=COMP_COLORS[2],edgecolor=INK,linewidth=.4,label=COMP_LABELS[2])
    a.set(ylabel='Writes (TiB)',ylim=(0,1000),yticks=[0,250,500])
    a.legend(loc='upper center',ncol=2,fontsize=fs(7.2),columnspacing=.25,handlelength=.65,handletextpad=.25,
             borderpad=0,borderaxespad=.08,labelspacing=.05)
    a.grid(False)
    for windows,color,marker in ((1,BLUE,'o'),(5,CORAL,'s')):
        values=[r[f'total_extra_write_{windows}_window'+('s' if windows==5 else '')+'_tib']/windows for r in rows]
        b.plot(x,values,color=color,marker=marker,markeredgecolor=INK,markeredgewidth=.3,
               linewidth=1.3,label=f'{windows} window'+('s' if windows==5 else ''))
    b.set(ylabel='Extra writes\n(TiB/window)',ylim=(290,575),yticks=[300,400,500])
    b.yaxis.label.set_linespacing(1.1)
    b.legend(loc='upper center',ncol=2,fontsize=fs(7.2),columnspacing=.7,handlelength=1,markerscale=1.12,
             borderpad=.1,borderaxespad=.1)
    for ax in (a,b):
        ax.set_xlim(-.5,len(rows)-.5)
        ax.set_xticks(x,[f"{r['eta']:.2f}" for r in rows])
        ax.set_xlabel('Retention parameter η')
    subtitle(a, '(a) GC and migration writes')
    subtitle(b, '(b) Cost over layout lifetime')
    export(fig,'fig07-eta-tradeoff')
    rows=sorted(table('alpha-migration-cost.csv'),key=lambda r:r['alpha'])
    fig,(a,b),fs=paired_canvas(8);x=np.arange(len(rows))
    direct=np.array([r['migration_tib'] for r in rows]);gc=np.array([r['migration_gc_tib'] for r in rows])
    a.bar(x,direct,width=.4,color=COMP_COLORS[1],edgecolor=INK,linewidth=.4,hatch='//',label=COMP_LABELS[1])
    a.bar(x,gc,bottom=direct,width=.4,color=COMP_COLORS[2],edgecolor=INK,linewidth=.4,label=COMP_LABELS[2])
    a.set(ylabel='Writes (TiB)',ylim=(0,375),yticks=[0,100,200])
    a.legend(loc='upper center',ncol=1,fontsize=fs(7.2),handlelength=.8,handletextpad=.4,
             borderpad=0,borderaxespad=.1,labelspacing=.1)
    a.grid(False)
    times=[r['normalized_transmission_time'] for r in rows]
    b.plot(x,times,color=CORAL,marker='o',linewidth=1.6,markeredgecolor=INK,markeredgewidth=.3)
    b.axhline(1,color='#999999',linestyle='--',linewidth=.6)
    b.set(ylabel='Norm. time',ylim=(.96,1.72),yticks=[1,1.2,1.4])
    b.grid(False)
    for xx,yy,row in zip(x[:2],times[:2],rows[:2]):
        b.annotate(f"{int(row['waves'])} batches",xy=(xx,yy),xytext=(6 if xx == 0 else 0,18),
                   textcoords='offset points',ha='center',va='bottom',fontsize=fs(7.2))
    assert rows[-2]['waves'] == rows[-1]['waves']
    b.plot([x[-2],x[-2],x[-1],x[-1]],[1.05,1.085,1.085,1.05],color=INK,linewidth=.5)
    b.text((x[-2]+x[-1])/2,1.12,f"{int(rows[-1]['waves'])} batches",
           ha='center',va='bottom',fontsize=fs(7.2))
    for ax in (a,b):
        ax.set(xlim=(-.5,len(rows)-.5),xlabel='Copy-occupancy cap α')
        ax.set_xticks(x,[f"{r['alpha']:.2f}" for r in rows])
    subtitle(a, '(a) Migration-related writes')
    subtitle(b, '(b) Batches transmission time')
    export(fig,'fig08-alpha-tradeoff')
