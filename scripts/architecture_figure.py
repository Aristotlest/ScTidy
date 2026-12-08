"""README figure: scTidy module layers (top) and workflow (bottom), docs/images/architecture.png.

usage: python -I -B scripts/architecture_figure.py docs/images/architecture

Top: the five module layers of docs/MODULE_LAYERS.md (core 0; analysis and plotting 1; sc 2;
spatial 3) between the inputs and outputs. Bottom: FASTQ to AnnData, the 13 steps with the two
optional steps, the same run as sample-dict calls, and optional downstream analyses. Every function
name in the figure is a public scTidy function. 180 mm wide; no text below 8 pt.
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from matplotlib.path import Path as MplPath
import matplotlib.patches as mpatches
INK, INK2 = '#191919', '#666666'
EDGE = '#9a9a9a'
SCTIDY, SCTIDY_PALE = '#257de0', '#e3eefc'
# Okabe-Ito hues (colour-blind safe); second value is the box fill
DOMAIN = {'single-cell': ('#009e73', '#e0f3ec'), 'spatial': ('#e69f00', '#fcf0d6'),
          'downstream': ('#cc79a7', '#f7e6ef')}

MONO = 'DejaVu Sans Mono'
# font sizes (pt at printed size; nothing below 8 pt)
FS = 8.0          # body text, box labels, code, function names
FS_H = 8.5        # row titles, domain titles, group headings in bars
FS_IO = 9.0       # Inputs / Outputs titles
FS_CORE = 9.5     # 'ScTidy tidy core'
LH = 0.142        # line pitch (in) for 8 pt text
BAR_FILL, BAR_EDGE = '#ececec', '#8a8a8a'

# Architecture data (fig1b); '\n' marks a line wrap only
INPUTS = {
    'title': 'Inputs',
    'groups': [
        ('Data files', ['10x matrices,\nh5ad', 'one or many\nsamples', 'Seurat .rds\nfrom R']),
        ('Spatial', ['Visium,\nVisium HD', 'Stereo-seq', 'one or many\nslices'])
    ]
}

OUTPUTS = {
    'title': 'Outputs',
    'groups': [
        ('Data', ['h5ad with\nhistory', 'tables\n(CSV, TSV)']),
        ('Visualization', ['figures\n(PDF, PNG)']),
        ('Documentation', ['Methods text', 'provenance'])
    ]
}

# Layers above the core (docs/MODULE_LAYERS.md); a module imports only its own or lower layers
DOMAINS = [
    ('Analysis + plotting', 'layer 1, platform-independent', 'downstream',
     ['bulk / pseudobulk DE:', '  limma, edgeR, DESeq2', 'GSEA, ORA, GSVA',
      'glmGamPoi, SCTransform models', 'figures: embeddings,', '  violins, GSEA, time course']),
    ('Single cell', 'layer 2', 'single-cell',
     ['load_samples, QC report', 'cell calling, SoupX', 'scDblFinder, Scrublet',
      'Harmony, CCA/RPCA, fastMNN', 'SNN clustering, UMAP, markers', 'SingleR, Monocle, velocity',
      'CellChat, NicheNet, pySCENIC']),
    ('Spatial', 'layer 3', 'spatial',
     ['Visium, Visium HD, Stereo-seq', 'readers keep coordinates', 'spatial SCTransform',
      'BANKSY, niches', 'RCTD per slice', 'spatially variable features']),
]

CORE_ITEMS = [
    'sctidy_object (one AnnData), sctidy_dict ({sample: object}):\nsame methods, non-mutating by default',
    'dplyr-style verbs: filter, mutate, count, join, pivot, ...',
    'IO (h5ad, h5ad_dict, session), history, shared R numerics'
]

CODE_LINES = [
    'tab = (obj >>> filter("pct_mt < 5")',
    '           >>> mutate(log_umi="log10(nCount_RNA)")',
    '           >>> count("sample", "celltype"))'
]

CODE_NOTE = '>>> via IPython (opt-in) or .pyp;\nequals obj.filter().mutate().count()'
BASE = ('AnnData / Scanpy', 'native objects: AnnData, Scanpy, NumPy/SciPy')
BARS = [
    ('Verified', 'ported methods vs R/Python references'),
    ('Recorded', 'call history → methods_text()')
]

# Workflow data (fig1a)
UP_TITLE = 'Upstream\nfq.gz →\nAnnData'
UP = ['fq.gz\n+ platform', 'run_omics_workflow',
      ['Cell Ranger / STARsolo', 'Space Ranger', 'SAW'],
      'read vendor\noutputs', 'AnnData']

STEP_TITLE = 'Step by step\n13 steps'
STEPS = ['1\nload', '2\ndbl', '3\nQC', '4\nnorm', '5\nHVG', '6\nscale', '7\nPCA',
         '8\nint', '9\nSNN', '10\nclus', '11\nUMAP', '12\nmark', '13\nMeth']
STEP_BREAK = 6          # steps 1-6 (with the two optional steps) on the first line, 7-13 on the second

INT_TITLE = 'Sample dict\none or many\nsamples'
INTEG = ['find_sample_paths +\nload_samples (1)', 'remove_doublets_\nscdblfinder (2)',
         'run_qc_report\n(3)', ('opt', 'SoupX', 'remove_ambient_rna'),
         'run_samples_integration\n(merge, 4-8)', 'run_samples_clustering\n(9-11)',
         'find_all_markers\n(12)', 'methods_text\n(13)']
INT_BREAK = 4           # loading to SoupX on the first line, integration to Methods on the second

DOWN_TITLE = 'Optional\ndownstream'
DOWNSTREAM = [
    ('Trajectory', [('Monocle 2', 'run_monocle2_trajectory'),
                    ('Monocle 3', 'run_monocle3_trajectory'),
                    ('Slingshot', 'run_slingshot'),
                    ('DPT', 'run_dpt')]),
    ('Velocity', [('scVelo', 'run_velocity'),
                  ('CellRank', 'run_cellrank_transition')]),
    ('Cell typing', [('SingleR', 'run_singler'),
                     ('inferCNV', 'run_infercnv')]),
    ('Cell-cell', [('CellChat', 'infer_cellchat_communication'),
                   ('NicheNet', 'run_nichenet')]),
    ('DE', [('limma', 'run_bulk_limma'),
            ('DESeq2', 'run_bulk_deseq2')])
]
# grid slot (column, position in column) of each downstream branch, in reading order
DOWN_SLOT = [(0, 0), (1, 0), (2, 0), (1, 1), (2, 1)]

CHECK = []
_R = {}


def tw(s, size=FS, **k):
    """Rendered width of a (possibly multi-line) string in inches."""
    t = _R['fig'].text(0, 0, s, fontsize=size, **k)
    w = t.get_window_extent(_R['r']).width / _R['fig'].dpi
    t.remove()
    return w


def box(ax, x, y, w, h, fc, ec, lw=0.8, r=0.05, ls='-'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}',
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=2))
    return (x, y, x + w, y + h)


def text(ax, ext, *a, **k):
    t = ax.text(*a, **k)
    CHECK.append((t, ext))
    return t


def arrow(ax, p0, p1, c=INK2, lw=0.9):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=7,
                                 lw=lw, color=c, shrinkA=0, shrinkB=0, zorder=6))


def icon(ax, kind, x, y, w, h, c):
    """Small schematic glyph."""
    rng = np.random.default_rng(3)
    if kind == 'single-cell':
        for cx, cy, n in [(0.25, 0.65, 14), (0.7, 0.72, 12), (0.5, 0.25, 14)]:
            p = rng.normal([cx, cy], 0.09, size=(n, 2)).clip(0.04, 0.96)
            ax.scatter(x + p[:, 0] * w, y + p[:, 1] * h, s=0.9, color=c, lw=0, zorder=3)
    elif kind == 'spatial':
        for i in range(7):
            for j in range(4):
                px, py = (i + 0.5 * (j % 2) + 0.5) / 7.6, (j + 0.5) / 4
                v = np.exp(-((px - 0.35) ** 2 + (py - 0.6) ** 2) / 0.12)
                ax.add_patch(Circle((x + px * w, y + py * h), 0.021, fc=c, ec='none',
                                    alpha=0.2 + 0.8 * v, zorder=3))
    else:
        t = np.linspace(0, 1, 30)
        ax.plot(x + t * 0.5 * w, y + h * (0.5 + 0.0 * t), color=c, lw=1.0, zorder=3)
        for s in (1, -1):
            ax.plot(x + (0.5 + 0.5 * t) * w, y + h * (0.5 + s * 0.42 * t ** 1.4),
                    color=c, lw=1.0, zorder=3)
        ax.scatter([x + 0.5 * w], [y + 0.5 * h], s=4, color=c, zorder=4)


IO_TOP, IO_GRP, IO_GAP = 0.34, 0.165, 0.05


def io_height(data):
    n = sum(len(it) for _, it in data['groups'])
    lines = sum(s.count('\n') + 1 for _, it in data['groups'] for s in it)
    return IO_TOP + len(data['groups']) * IO_GRP + lines * LH + n * 0.02 + (len(data['groups']) - 1) * IO_GAP + 0.06


def beautified_io_box(ax, x, y, w, h, data, is_input=True):
    """Enhanced I/O box with gradient background and decorative elements."""
    # Main box with shadow effect
    shadow_offset = 0.015
    ax.add_patch(FancyBboxPatch((x + shadow_offset, y - shadow_offset), w, h,
                                boxstyle='round,pad=0,rounding_size=0.05',
                                fc='#d0d0d0', ec='none', alpha=0.3, zorder=1))

    if is_input:
        base_color = np.array([0.95, 0.97, 1.0])  # Light blue tint
        accent = DOMAIN['single-cell'][0]
    else:
        base_color = np.array([0.97, 1.0, 0.95])  # Light green tint
        accent = DOMAIN['downstream'][0]

    ext = box(ax, x, y, w, h, base_color, accent, lw=1.2, r=0.05)

    # Decorative top bar
    bar_h = 0.22
    ax.add_patch(FancyBboxPatch((x, y + h - bar_h), w, bar_h,
                                boxstyle='round,pad=0,rounding_size=0.05',
                                fc=accent, ec='none', alpha=0.15, zorder=2))

    icon_x = x + 0.12
    icon_y = y + h - bar_h / 2 - 0.01
    icon_size = 0.05
    if is_input:
        pts = [[icon_x - icon_size/2, icon_y], [icon_x + icon_size/2, icon_y],
               [icon_x + icon_size/2, icon_y - icon_size/3],
               [icon_x + icon_size, icon_y + icon_size/6],
               [icon_x + icon_size/2, icon_y + icon_size*0.65],
               [icon_x + icon_size/2, icon_y + icon_size/3],
               [icon_x - icon_size/2, icon_y + icon_size/3]]
        path = MplPath(pts + [pts[0]])
        ax.add_patch(mpatches.PathPatch(path, fc=accent, ec='none', alpha=0.7, zorder=3))
    else:
        check_pts = [[icon_x - icon_size*0.3, icon_y],
                     [icon_x, icon_y - icon_size*0.5],
                     [icon_x + icon_size*0.6, icon_y + icon_size*0.3],
                     [icon_x, icon_y + icon_size*0.1],
                     [icon_x - icon_size*0.3, icon_y]]
        ax.add_patch(mpatches.PathPatch(MplPath(check_pts), fc=accent, ec='none', alpha=0.7,
                                        lw=2, zorder=3))

    text(ax, ext, x + 0.23, y + h - bar_h / 2, data['title'],
         fontsize=FS_IO, fontweight='bold', color=accent, va='center')

    y_cursor = y + h - IO_TOP
    for gi, (group_title, items) in enumerate(data['groups']):
        if gi:
            y_cursor -= IO_GAP
        text(ax, ext, x + 0.08, y_cursor, group_title,
             fontsize=FS, fontweight='bold', color=INK, va='top')
        y_cursor -= IO_GRP
        for item in items:
            ax.add_patch(Circle((x + 0.12, y_cursor - 0.055), 0.014,
                                fc=accent, ec='none', alpha=0.6, zorder=3))
            text(ax, ext, x + 0.17, y_cursor, item,
                 fontsize=FS, color=INK2, va='top', linespacing=1.15)
            y_cursor -= LH * (item.count('\n') + 1) + 0.02
    return ext


def flow_row(ax, y, h, items, widths, x0, gap_, fc, ec, arrows=True, ls=1.15):
    """Draw a horizontal row of boxes with the given widths, starting at x0."""
    exts, x = [], x0
    for item, fw in zip(items, widths):
        if isinstance(item, tuple):          # ('opt', label, function): optional step, dashed
            bext = box(ax, x, y, fw, h, '#ffffff', ec, lw=0.7, r=0.03, ls=(0, (2.5, 1.5)))
            text(ax, bext, x + fw / 2, y + h * 0.70, item[1], fontsize=FS, color=INK2,
                 ha='center', va='center', style='italic')
            text(ax, bext, x + fw / 2, y + h * 0.30, item[2], fontsize=FS, family=MONO,
                 color=INK2, ha='center', va='center')
            exts.append([bext])
        elif isinstance(item, list):
            n, sg = len(item), 0.03
            bh = (h - (n - 1) * sg) / n
            sub = []
            for j, s in enumerate(item):
                by = y + h - (j + 1) * bh - j * sg
                bext = box(ax, x, by, fw, bh, fc, ec, lw=0.6, r=0.02)
                text(ax, bext, x + fw / 2, by + bh / 2, s, fontsize=FS,
                     color=INK, ha='center', va='center')
                sub.append(bext)
            exts.append(sub)
        else:
            bext = box(ax, x, y, fw, h, fc, ec, lw=0.6, r=0.03)
            text(ax, bext, x + fw / 2, y + h / 2, item, fontsize=FS,
                 color=INK, ha='center', va='center', linespacing=ls)
            exts.append([bext])
        x += fw + gap_
    if arrows:
        for a, b in zip(exts, exts[1:]):
            for ea in a:
                for eb in b:
                    arrow(ax, (ea[2] + 0.01, (ea[1] + ea[3]) / 2),
                          (eb[0] - 0.01, (eb[1] + eb[3]) / 2), lw=0.7)
    return exts


def row_title(ax, ext_all, x, y, s, va='center'):
    text(ax, ext_all, x, y, s, fontsize=FS_H, fontweight='bold', color=INK, va=va,
         linespacing=1.1)


def snake(ax, e_from, e_to, y_mid, c=INK2, lw=0.7):
    """Connector from the bottom of the last box of one line to the top of the first box of the next."""
    xa = (e_from[0] + e_from[2]) / 2
    xb = (e_to[0] + e_to[2]) / 2
    ax.plot([xa, xa, xb], [e_from[1], y_mid, y_mid], color=c, lw=lw, zorder=6)
    arrow(ax, (xb, y_mid), (xb, e_to[3] + 0.005), c=c, lw=lw)


def main(out):
    W = 7.09
    m = 0.04
    fig = plt.figure(figsize=(W, 9.0))
    _R['fig'], _R['r'] = fig, fig.canvas.get_renderer()

    # ---------------- horizontal layout
    bar_w, b_g = 0.30, 0.06
    vx, rx = m, W - m - bar_w                     # side bars span the whole architecture block
    ix0, ix1 = vx + bar_w + b_g, rx - b_g         # inner area between the bars
    io_w, a_g = 1.20, 0.12
    sx = ix0 + io_w + a_g                          # core / base stack
    sw = ix1 - io_w - a_g - sx
    d_gap = 0.08
    dw = (ix1 - ix0 - 2 * d_gap) / 3

    # ---------------- vertical sizes (architecture)
    dom_top_pad, dom_items0 = 0.07, 0.37
    dom_h = dom_items0 + max(len(d[3]) for d in DOMAINS) * LH + 0.07
    n_core_lines = sum(s.count('\n') + 1 for s in CORE_ITEMS)
    code_lines = len(CODE_LINES) + CODE_NOTE.count('\n') + 1
    code_lh = 0.135
    kh = 0.06 + code_lines * code_lh + 0.06
    core_h = 0.30 + n_core_lines * LH + 0.04 + kh + 0.07
    base_h = 0.40
    gap = 0.07
    low_h = max(core_h + gap + base_h, io_height(INPUTS), io_height(OUTPUTS))
    arch_h = dom_h + gap + low_h

    # ---------------- vertical sizes (workflow)
    up_h, st_h, in_h = 0.58, 0.33, 0.35
    g_up_st, g_line, g_in_dn = 0.17, 0.15, 0.24
    hd_h, it_h, it_g, hd_g, cat_g = 0.20, 0.295, 0.025, 0.035, 0.10

    def cat_h(n):
        return hd_h + hd_g + n * it_h + (n - 1) * it_g

    ncol = 1 + max(c for c, _ in DOWN_SLOT)
    col_h = [0.0] * ncol
    for (c, _), (_, meths) in zip(DOWN_SLOT, DOWNSTREAM):
        col_h[c] += cat_h(len(meths)) + (cat_g if col_h[c] else 0)
    down_h = max(col_h)
    pad_t, pad_b = 0.07, 0.07
    work_h = (pad_t + up_h + g_up_st + 2 * st_h + g_line + 0.13 + 2 * in_h + g_line + g_in_dn
              + down_h + pad_b)
    section_gap = 0.12
    H = round(2 * m + arch_h + section_gap + work_h, 3)
    fig.set_size_inches(W, H)

    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis('off')

    # === ARCHITECTURE (top) ===
    top = H - m
    y_arch0 = top - arch_h
    yd = top - dom_h                       # domain row
    y0 = y_arch0                           # base layer
    yc = y0 + base_h + gap                 # core
    # centre core + base inside the lower band
    lower_top = yd - gap
    extra = (lower_top - y_arch0) - (core_h + gap + base_h)
    y0 += extra / 2
    yc += extra / 2

    # Base layer
    ext = box(ax, sx, y0, sw, base_h, '#ffffff', EDGE, lw=0.8, ls=(0, (3, 2)))
    text(ax, ext, sx + 0.1, y0 + base_h - 0.07, BASE[0],
         fontsize=FS_H, fontweight='bold', color=INK2, va='top')
    text(ax, ext, sx + 0.1, y0 + 0.07, BASE[1],
         fontsize=FS, color=INK2, va='bottom')

    # Core
    ext = box(ax, sx, yc, sw, core_h, SCTIDY_PALE, SCTIDY, lw=1.3)
    text(ax, ext, sx + 0.09, yc + core_h - 0.07, 'scTidy core (layer 0)',
         fontsize=FS_CORE, fontweight='bold', color=SCTIDY, va='top')
    text(ax, ext, sx + sw - 0.09, yc + core_h - 0.085,
         'one object, one interface',
         fontsize=FS, color=INK2, va='top', ha='right', style='italic')

    yy = yc + core_h - 0.30
    for s in CORE_ITEMS:
        text(ax, ext, sx + 0.09, yy, '•', fontsize=FS, color=INK, va='top')
        text(ax, ext, sx + 0.19, yy, s, fontsize=FS, color=INK, va='top', linespacing=1.15)
        yy -= LH * (s.count('\n') + 1)

    # Code box
    kx, kw = sx + 0.06, sw - 0.12
    ky = yc + 0.07
    kext = box(ax, kx, ky, kw, kh, '#ffffff', SCTIDY, lw=0.6, r=0.03)
    for i, s in enumerate(CODE_LINES):
        text(ax, kext, kx + 0.04, ky + kh - 0.06 - i * code_lh, s,
             fontsize=FS, family=MONO, color=INK, va='top')
    text(ax, kext, kx + 0.04, ky + 0.06, CODE_NOTE,
         fontsize=FS, color=INK2, va='bottom', style='italic', linespacing=1.15)

    # Domains
    for k, (t, sub, kind, items) in enumerate(DOMAINS):
        c, light = DOMAIN[kind]
        x = ix0 + k * (dw + d_gap)
        ext = box(ax, x, yd, dw, dom_h, light, c, lw=1.0)
        text(ax, ext, x + 0.08, yd + dom_h - dom_top_pad, t,
             fontsize=FS_H + 0.5, fontweight='bold', color=INK, va='top')
        if sub:
            text(ax, ext, x + 0.08, yd + dom_h - 0.235, sub,
                 fontsize=FS, color=INK2, va='top', style='italic')
        icon(ax, kind, x + dw - 0.52, yd + dom_h - 0.30, 0.44, 0.23, c)
        for i, s in enumerate(items):
            text(ax, ext, x + 0.08, yd + dom_h - dom_items0 - i * LH, s,
                 fontsize=FS, color=INK2, va='top')

    # Bars (span the architecture block)
    for bx, (t, body) in zip((vx, rx), BARS):
        ext = box(ax, bx, y_arch0, bar_w, arch_h, BAR_FILL, BAR_EDGE, lw=0.8)
        cxm = bx + bar_w / 2
        text(ax, ext, cxm - 0.062, y_arch0 + arch_h / 2, t,
             fontsize=FS_H, fontweight='bold', color=INK, rotation=90,
             ha='center', va='center')
        text(ax, ext, cxm + 0.065, y_arch0 + arch_h / 2, body,
             fontsize=FS, color=INK2, rotation=90, ha='center', va='center')

    # Beautified I/O boxes
    ymid = yc + core_h / 2
    ih, oh = io_height(INPUTS), io_height(OUTPUTS)
    lo_mid = (y_arch0 + lower_top) / 2
    beautified_io_box(ax, ix0, lo_mid - ih / 2, io_w, ih, INPUTS, is_input=True)
    beautified_io_box(ax, ix1 - io_w, lo_mid - oh / 2, io_w, oh, OUTPUTS, is_input=False)

    # Arrows
    arrow(ax, (ix0 + io_w, ymid), (sx, ymid))
    arrow(ax, (sx + sw, ymid), (ix1 - io_w, ymid))

    # === WORKFLOW (bottom) ===
    c_sc, l_sc = DOMAIN['single-cell']
    c_down, l_down = DOMAIN['downstream']
    ext_all = box(ax, m, m, W - 2 * m, work_h, '#ffffff', c_sc, lw=0.8)
    tx = m + 0.08                    # row titles
    x0, x1 = 1.02, W - m - 0.08      # row content
    cw = x1 - x0

    y_up = m + work_h - pad_t - up_h
    y_st1 = y_up - g_up_st - st_h
    y_st2 = y_st1 - g_line - st_h
    y_in1 = y_st2 - 0.13 - in_h
    y_in2 = y_in1 - g_line - in_h
    y_dn_top = y_in2 - g_in_dn

    # Upstream row: box widths from text, spare width shared equally
    pad, agap = 0.16, 0.17
    need = [max(tw(s) for s in it) + pad if isinstance(it, list) else tw(it) + pad for it in UP]
    spare = (cw - sum(need) - (len(UP) - 1) * agap) / len(UP)
    row_title(ax, ext_all, tx, y_up + up_h / 2, UP_TITLE)
    up_exts = flow_row(ax, y_up, up_h, UP, [w + spare for w in need], x0, agap, '#ffffff', c_sc)

    # Step rows: thirteen numbered steps, two optional steps drawn dashed in place
    row_title(ax, ext_all, tx, (y_st1 + y_st2 + st_h) / 2, STEP_TITLE)
    items = []
    for i, s in enumerate(STEPS, 1):
        if i == 4:
            items.append(('opt', 'SoupX', 'remove_ambient_rna'))
        if i == 6:
            items.append(('opt', 'Cell cycle', 'score_cell_cycle'))
        items.append(('step', s, i))
    gap_s = 0.045
    w_opt = {f: tw(f, family=MONO) + 0.14 for f in ('remove_ambient_rna', 'score_cell_cycle')}
    n1 = sum(1 for it in items if it[0] == 'step' and it[2] <= STEP_BREAK)
    line1 = [it for it in items if it[0] == 'opt' or it[2] <= STEP_BREAK]
    w_num = (cw - (len(line1) - 1) * gap_s - sum(w_opt.values())) / n1
    step_exts, opt_exts, lines = [], [], [[], []]
    x = x0
    for it in items:
        ln = 0 if (it[0] == 'opt' or it[2] <= STEP_BREAK) else 1
        ys = y_st1 if ln == 0 else y_st2
        if ln == 1 and not lines[1]:
            x = x0
        if it[0] == 'step':
            w = w_num
            e = box(ax, x, ys, w, st_h, l_sc, c_sc, lw=0.6, r=0.03)
            text(ax, e, x + w / 2, ys + st_h / 2, it[1], fontsize=FS,
                 color=INK, ha='center', va='center', linespacing=1.15)
            step_exts.append([e])
        else:
            w = w_opt[it[2]]
            e = box(ax, x, ys, w, st_h, '#ffffff', c_sc, lw=0.7,
                    r=0.03, ls=(0, (2.5, 1.5)))
            text(ax, e, x + w / 2, ys + st_h * 0.71, it[1], fontsize=FS,
                 color=INK2, ha='center', va='center', style='italic')
            text(ax, e, x + w / 2, ys + st_h * 0.29, it[2], fontsize=FS,
                 family=MONO, color=INK2, ha='center', va='center')
            opt_exts.append(e)
        lines[ln].append(e)
        x += w + gap_s
    for ln, ys in ((0, y_st1), (1, y_st2)):
        for e0, e1 in zip(lines[ln], lines[ln][1:]):
            ax.plot([e0[2], e1[0]], [ys + st_h / 2] * 2, color=INK2, lw=0.6, zorder=6)
    snake(ax, lines[0][-1], lines[1][0], (y_st1 + y_st2 + st_h) / 2)

    # Integrated rows
    row_title(ax, ext_all, tx, (y_in1 + y_in2 + in_h) / 2, INT_TITLE)
    int_exts = []
    for part, yi in ((INTEG[:INT_BREAK], y_in1), (INTEG[INT_BREAK:], y_in2)):
        need = [(tw(s[2], family=MONO) if isinstance(s, tuple) else tw(s)) + 0.2 for s in part]
        int_exts += flow_row(ax, yi, in_h, part, need, x0, 0.2, '#ffffff', c_sc, ls=1.3)
    snake(ax, int_exts[INT_BREAK - 1][0], int_exts[INT_BREAK][0], (y_in1 + y_in2 + in_h) / 2)

    # Connector: upstream AnnData -> step 1
    a_ext = up_exts[-1][0]
    b_ext = step_exts[0][0]
    snake(ax, a_ext, b_ext, (a_ext[1] + b_ext[3]) / 2, lw=0.8)

    # Downstream branches: grid of columns, branches in reading order
    row_title(ax, ext_all, tx, y_dn_top - 0.02, DOWN_TITLE, va='top')
    cols = sorted({c for c, _ in DOWN_SLOT})
    col_need = []
    for c in cols:
        ws = [max(tw(cat, fontweight='bold'), *(max(tw(mm), tw(f, family=MONO)) for mm, f in meths))
              for (cc, _), (cat, meths) in zip(DOWN_SLOT, DOWNSTREAM) if cc == c]
        col_need.append(max(ws) + 0.16)
    c_gap = 0.22
    spare = (cw - sum(col_need) - (len(cols) - 1) * c_gap) / len(cols)
    col_x, x = [], x0
    for wneed in col_need:
        col_x.append((x, wneed + spare))
        x += wneed + spare + c_gap

    branch_ext = int_exts[INTEG.index('find_all_markers\n(12)')][0]
    branch_x = (branch_ext[0] + branch_ext[2]) / 2
    bus_y = y_dn_top + g_in_dn * 0.45
    col_y = {c: y_dn_top for c in cols}
    for (c, pos), (category, methods) in zip(DOWN_SLOT, DOWNSTREAM):
        x, bw = col_x[c]
        if pos:
            col_y[c] -= cat_g
        y_cat = col_y[c] - hd_h
        cat_ext = box(ax, x, y_cat, bw, hd_h, l_down, c_down, lw=0.8, r=0.03)
        text(ax, cat_ext, x + bw / 2, y_cat + hd_h / 2, category,
             fontsize=FS, fontweight='bold', color=INK, ha='center', va='center')
        y_m = y_cat - hd_g
        for method, func in methods:
            y_m -= it_h
            m_ext = box(ax, x, y_m, bw, it_h, '#ffffff', c_down, lw=0.5, r=0.02)
            text(ax, m_ext, x + bw / 2, y_m + it_h * 0.71, method,
                 fontsize=FS, color=INK2, ha='center', va='center')
            text(ax, m_ext, x + bw / 2, y_m + it_h * 0.29, func,
                 fontsize=FS, family=MONO, color=INK2, ha='center', va='center')
            y_m -= it_g
        col_y[c] = y_m + it_g

        mid_x = x + bw / 2
        if pos == 0:
            ax.plot([branch_x, branch_x, mid_x], [branch_ext[1] - 0.005, bus_y, bus_y],
                    color=c_down, lw=0.7, alpha=0.7, zorder=6)
            arrow(ax, (mid_x, bus_y), (mid_x, y_cat + hd_h), c=c_down, lw=0.7)
        else:
            # route down the gutter left of the column, then into the header from the left
            gx = x - c_gap / 2
            ax.plot([branch_x, branch_x, gx, gx], [branch_ext[1] - 0.005, bus_y, bus_y, y_cat + hd_h / 2],
                    color=c_down, lw=0.7, alpha=0.7, zorder=6)
            arrow(ax, (gx, y_cat + hd_h / 2), (x, y_cat + hd_h / 2), c=c_down, lw=0.7)

    # Check bounds
    fig.canvas.draw()
    inv = ax.transData.inverted()
    bad = []
    for t, (bx0, by0, bx1, by1) in CHECK:
        (a, b), (c, d) = inv.transform(t.get_window_extent())
        if not (bx0 + 0.02 <= a and c <= bx1 - 0.02 and by0 + 0.01 <= b and d <= by1 - 0.01):
            bad.append((t.get_text()[:25], round(a - bx0, 3), round(c - bx1, 3), round(b - by0, 3),
                        round(d - by1, 3)))
    if bad:
        print('WARNING: text overflow:', len(bad), 'items')
        for tag, *dd in bad:
            print('  ', repr(tag), 'dx0, dx1, dy0, dy1 =', dd)
    sizes = sorted({t.get_fontsize() for t in ax.texts})
    print(f'architecture: {len(CHECK)} text items, {W}×{H:.2f} in ({W * 25.4:.1f}×{H * 25.4:.1f} mm); '
          f'font sizes {sizes}')
    fig.savefig(f'{out}.png', dpi=600)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
