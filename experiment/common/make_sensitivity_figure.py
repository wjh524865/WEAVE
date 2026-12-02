"""Section 5.5: three sensitivity panels at the accepted single-column scale.

Read the supplied aggregate CSVs unchanged. Panel (a) varies OP, (b) varies
SSD-internal separation, and (c) varies the role-generation threshold.
The existing layout renderer owns typography, palette, and drawing utilities;
this entry point owns only the new data-to-panel mapping and its compact layout.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path

from . import make_layout_figures as style
from matplotlib.backends.backend_pdf import PdfFile, RendererPdf
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import Bbox
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / 'results/paper/04_sensitivity/data'
NAME = 'fig09-sensitivity'
WIDTH, FRAME_HEIGHT = style.DISPLAY_SINGLE_PT, style.BASE_PANEL_PT
FS = style.REFERENCE_SCALE
TITLE_PT = 7.5 * FS * style.PAIRED_FONT_RATIO
LEGEND_PT = 5.2


def read_csv(filename):
    with (SOURCE / filename).open(newline='') as stream:
        return list(csv.DictReader(stream))


def build_figure():
    """Use publication points directly so single-column insertion is 1:1."""
    waf = read_csv('sensitivity-business-waf.csv')
    formation = read_csv('q-role-formation.csv')
    lookup = {(r['system'], r['parameter'], r['parameter_value']):
              float(r['business_waf']) for r in waf}
    roles = {(r['role'], r['q']): float(r['role_formation_pct']) for r in formation}
    plt.rcParams.update({
        'font.family': 'Arial', 'font.size': 7.5 * FS,
        'axes.labelsize': 7.5 * FS, 'axes.labelweight': 'normal',
        'axes.titlesize': TITLE_PT, 'axes.titleweight': 'bold',
        'xtick.labelsize': 7 * FS, 'ytick.labelsize': 7 * FS,
        'legend.fontsize': LEGEND_PT, 'axes.linewidth': .65 * FS,
        'pdf.fonttype': 42, 'svg.fonttype': 'none',
        'xtick.major.width': .65 * FS, 'ytick.major.width': .65 * FS,
    })
    canvas_height = FRAME_HEIGHT + 48.0
    fig = plt.figure(figsize=(WIDTH / 72, canvas_height / 72))
    fig.set_dpi(72)
    # Identical plot rectangles; only the first WAF axis is labelled.
    left, right, gap = 16.2, 20.0, 12.5
    panel_width = (WIDTH - left - right - 2 * gap) / 3
    bottom = 24.0
    layout = fig.add_gridspec(1, 3, left=left / WIDTH, right=1 - right / WIDTH,
                             bottom=bottom / canvas_height,
                             top=(bottom + FRAME_HEIGHT) / canvas_height,
                             wspace=gap / panel_width)
    axes = [fig.add_subplot(layout[0, i]) for i in range(3)]
    a, b, c = axes
    for i, ax in enumerate(axes):
        ax.set(ylim=(1, 4.5), yticks=[1, 2, 3, 4])
        ax.tick_params(axis='x', pad=1.1)
        ax.tick_params(axis='y', labelleft=i == 0)
        style.grid(ax)
    a.set_ylabel('WAF', labelpad=.5)
    titles = ('(a) OP ratio', '(b) Internal mechanism', '(c) Role generation')
    for ax, title in zip(axes, titles):
        style.subtitle(ax, title)
        ax.title.set_fontsize(TITLE_PT)

    op = ('0.10', '0.15', '0.20')
    methods = ('balance', 'weave')
    for method in methods:
        label, color, marker, linestyle = style.METHODS[method]
        a.plot(range(3), [lookup[method, 'op', value] for value in op],
               color=color, marker=marker, linestyle=linestyle,
               linewidth=(1.6 if method == 'weave' else 1) * FS,
               markersize=2.8 * FS, markeredgecolor=style.INK,
               markeredgewidth=.3 * FS, label=label, zorder=3)
    a.set(xlim=(-.25, 2.25), xticks=range(3), xticklabels=['10', '15', '20'],
          xlabel='OP ratio (%)')

    mechanism = ('sepgc', 'sepbit', 'minos')
    for method, offset in zip(methods, (-.15, .15)):
        values = np.array([lookup[method, 'internal_mechanism', m] for m in mechanism])
        b.bar(np.arange(3) + offset, values - 1, bottom=1, width=.28,
              color=style.METHODS[method][1], edgecolor=style.INK,
              linewidth=.35 * FS, hatch='///' if method == 'weave' else None,
              zorder=3)
    b.set(xlim=(-.36, 2.36), xticks=range(3),
          xticklabels=['SepGC', 'SepBIT', 'MINOS'], xlabel='Mechanism')
    b.tick_params(axis='x', labelsize=6 * FS)

    q = ('0.60', '0.70', '0.80')
    c.plot(range(3), [lookup['weave', 'q', value] for value in q],
           color=style.INK, marker='D', linestyle='--', linewidth=1.1 * FS,
           markersize=2.6 * FS, markeredgewidth=.3 * FS, label='WAF', zorder=4)
    c.set(xlim=(-.25, 2.25), xticks=range(3), xticklabels=q, xlabel=r'Threshold $q$')
    role_axis = c.twinx()
    role_axis.patch.set_visible(False)
    role_axis.set(ylim=(70, 90), yticks=[70, 80, 90])
    role_axis.tick_params(axis='y', pad=.9, labelsize=6.5 * FS)
    role_axis.set_ylabel(r'$C_d$ (%)', fontsize=7.5 * FS, labelpad=.6)
    role_styles = (('R0', '#B85F46', 'o', '-'),
                   ('R1', style.CORAL, 's', '--'),
                   ('R2', style.PEACH, '^', '-.'))
    for role, color, marker, linestyle in role_styles:
        role_axis.plot(range(3), [roles[role, value] for value in q],
                       color=color, marker=marker, linestyle=linestyle,
                       linewidth=1.05 * FS, markersize=2.6 * FS,
                       markeredgecolor=style.INK, markeredgewidth=.3 * FS,
                       label=role, zorder=3)

    # Each panel owns its legend; all three legends occupy the same single row.
    line_handles = [Line2D([], [], label=style.METHODS[m][0], color=style.METHODS[m][1],
                           marker=style.METHODS[m][2], linestyle=style.METHODS[m][3],
                           linewidth=.8, markersize=2.1, markeredgecolor=style.INK,
                           markeredgewidth=.25) for m in methods]
    bar_handles = [Patch(facecolor=style.METHODS[m][1], edgecolor=style.INK,
                         linewidth=.3, hatch='///' if m == 'weave' else None,
                         label=style.METHODS[m][0]) for m in methods]
    metric_handles = [Line2D([], [], label='WAF', color=style.INK, marker='D',
                             linestyle='--', linewidth=.8, markersize=2.1)]
    metric_handles += [Line2D([], [], label=role, color=color, marker=marker,
                              linestyle=linestyle, linewidth=.8, markersize=2.1,
                              markeredgecolor=style.INK, markeredgewidth=.25)
                       for role, color, marker, linestyle in role_styles]
    legends = []
    legend_y = (bottom + FRAME_HEIGHT + 10) / canvas_height
    for ax, handles in zip(axes, (line_handles, bar_handles, metric_handles)):
        center = ax.get_position().x0 + ax.get_position().width / 2
        legend = fig.legend(handles=handles, loc='lower center', ncol=len(handles),
                            bbox_to_anchor=(center, legend_y), fontsize=LEGEND_PT,
                            borderaxespad=0, borderpad=0, handlelength=.8,
                            handleheight=.65, handletextpad=.2,
                            columnspacing=.3, labelspacing=0)
        style.emphasize(legend)
        legends.append(legend)

    fig.align_xlabels(axes)
    fig.canvas.draw()
    style.vector_hatches(fig)
    style.require_matplotlib_panel_alignment(
        fig, exclude_axes=[role_axis], tolerance_pt=1.5, strict=True,
        json_out=style.QA / (NAME + '.alignment.json'))

    # Crop only vertical whitespace. The physical width and all font sizes stay fixed.
    metrics_file = PdfFile(io.BytesIO())
    metrics_file.newPage(*fig.get_size_inches())
    renderer = RendererPdf(metrics_file, 72, fig.get_figheight(), fig.get_figwidth())
    fig.draw(renderer)
    xlabel_anchors = [ax.xaxis.label.get_position()[1] for ax in axes]
    assert max(xlabel_anchors) - min(xlabel_anchors) < 1e-6
    legend_bounds = [list(legend.get_window_extent(renderer).extents) for legend in legends]
    assert max(bounds[1] for bounds in legend_bounds) - min(bounds[1] for bounds in legend_bounds) < .1
    assert all(legend_bounds[i][2] + 2 < legend_bounds[i + 1][0] for i in range(2))
    title_bounds = [ax.title.get_window_extent(renderer) for ax in axes]
    assert all(title_bounds[i].x1 + 2 < title_bounds[i + 1].x0 for i in range(2))
    tight = fig.get_tightbbox(renderer)
    assert tight.x0 >= 0 and tight.x1 * 72 <= WIDTH, ('horizontal crop', tight.extents)
    crop = Bbox.from_extents(0, tight.y0 - 1.5 / 72, WIDTH / 72, tight.y1 + 1.5 / 72)
    metrics_file.finalize()
    metrics_file.close()
    fig.savefig(style.ASSETS / f'{NAME}.pdf', bbox_inches=crop)
    fig.savefig(style.ASSETS / f'{NAME}.svg', bbox_inches=crop)
    fig.savefig(style.ASSETS / f'{NAME}.png', bbox_inches=crop, dpi=600)
    # Screen-only thumbnail; the scientific raster export above stays at 600 dpi.
    preview_dir = style.ASSETS.parent / 'previews'
    preview_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(style.ASSETS / f'{NAME}.png') as raster:
        preview_width = round(WIDTH * 2.8)
        preview_height = round(raster.height * preview_width / raster.width)
        raster.resize((preview_width, preview_height), Image.Resampling.LANCZOS).save(
            preview_dir / f'{NAME}.png')
    report = {
        'figure': NAME, 'width_pt': WIDTH, 'height_pt': crop.height * 72,
        'frame_width_pt': panel_width, 'frame_height_pt': FRAME_HEIGHT,
        'height_multiplier': style.HEIGHT_MULTIPLIER,
        'right_frame_margin_pt': right,
        'font_sizes_pt': {'axis': 7.5 * FS, 'title': TITLE_PT, 'ticks': 7 * FS,
                          'legend': LEGEND_PT, 'mechanism_ticks': 6 * FS},
        'xlabel_anchor_y_pt': xlabel_anchors,
        'single_line_titles': titles,
        'legend_bounds_pt': legend_bounds,
        'legend_entries': [[text.get_text() for text in legend.get_texts()] for legend in legends],
        'waf_limits': [1, 4.5], 'formation_limits_pct': [70, 90],
        'source_sha256': {name: hashlib.sha256((SOURCE / name).read_bytes()).hexdigest()
                          for name in ('sensitivity-business-waf.csv', 'q-role-formation.csv')},
        'data_scope': 'Supplied user-phase WAF aggregates; excludes migration writes. '
                      'OP uses the common available SSD subset per the supplied README.',
        'uncertainty': 'Only supplied aggregates are available; no intervals are inferred.',
        'layout': 'Equal-width three-panel single row; common WAF scale. '
                  'Right-axis Cd is solely for the three role curves in panel c.',
    }
    (style.QA / (NAME + '.layout.json')).write_text(json.dumps(report, indent=2) + '\n')
    plt.close(fig)
    print(json.dumps(report, indent=2))
