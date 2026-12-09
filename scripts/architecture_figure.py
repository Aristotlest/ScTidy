"""README figures: scTidy module layers (architecture.png) and the single-cell chain (workflow_chain.png).

usage: python -I -B scripts/architecture_figure.py docs/images

architecture.png: the module layers of docs/MODULE_LAYERS.md stacked top to bottom in layer order
(core 0; analysis and plotting 1; sc 2; spatial 3; the external AnnData/Scanpy base last) between
the inputs and outputs; the core shows a method chain, with the ``>>>`` pipe as the optional form.
180 mm wide.
workflow_chain.png: the single-cell workflow as one method chain (code as written, its step numbers,
what the Seurat route (default) and the scanpy route run for each call; 'shared' = one code path for
both routes) and the downstream analyses. About 8.0 in wide.
Every name in the figures is a public scTidy call; no text below 8 pt. Each run prints a text
overflow check per figure.
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
INK, INK2 = '#191919', '#666666'
EDGE = '#9a9a9a'
SHARED_GREY = '#8a8a8a'
SCTIDY, SCTIDY_PALE = '#257de0', '#e3eefc'
# Okabe-Ito hues (colour-blind safe); second value is the box fill
DOMAIN = {'single-cell': ('#009e73', '#e0f3ec'), 'spatial': ('#e69f00', '#fcf0d6'),
          'downstream': ('#cc79a7', '#f7e6ef')}
# the two single-cell routes (Okabe-Ito blue and vermillion); shared steps keep the single-cell green
ROUTE = {'seurat': ('#0072b2', '#dcebf5'), 'scanpy': ('#d55e00', '#fbe6d9')}

MONO = 'DejaVu Sans Mono'
# font sizes (pt at printed size; nothing below 8 pt)
FS = 8.0          # body text, box labels, code, function names
FS_H = 8.5        # row titles, domain titles, group headings in bars
FS_IO = 9.0       # Inputs / Outputs titles
FS_CORE = 9.5     # 'scTidy tidy core'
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

# Layers stacked under the core in layer order (docs/MODULE_LAYERS.md); a module imports only its
# own or lower-numbered layers. Items fill two columns (first column takes ceil(n / 2) lines).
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
    'sctidy_object (one AnnData), sctidy_dict ({sample: object}):\nsame methods; each returns a new object, so calls chain',
    'dplyr-style verbs: filter, mutate, count, join, pivot, ...',
    'IO (h5ad, h5ad_dict, session), history, shared R numerics'
]

CODE_LINES = [
    'tab = (obj.filter("pct_mt < 5")',
    '          .mutate(log_umi="log10(nCount_RNA)")',
    '          .count("sample_id", "celltype"))'
]
CODE_NOTE = 'optional pipe form (IPython, .pyp scripts):'
PIPE_LINE = 'obj >>> filter(...) >>> mutate(...) >>> count(...)'
BASE = ('AnnData / Scanpy', 'native objects: AnnData, Scanpy, NumPy/SciPy')
BARS = [
    ('Verified', 'ported methods vs R/Python references'),
    ('Recorded', 'call history → methods_text()')
]

# Workflow chain figure. Each row: (code, step badge, Seurat route lines, scanpy route lines, kind).
# The code column is one runnable chain (one sample or many); every name is a public scTidy call.
# Route lines: None = empty cell; SHARED or lines starting with 'shared' = one code path for both
# routes (grey italic, no route tick).
WORK_TITLE = 'Single-cell workflow: one chain of methods, one sample or many'
SHARED = ['shared']
CHAIN = [
    ('p = "10x_chromium"', None, None, None, 'code'),
    ('raw = (st.find_sample_paths("data", platform=p,', None, None, None, 'code'),
    ('                            matrix="raw")', None, None, None, 'code'),
    ('       .load_samples(platform=p, matrix="raw"))', None, None, None, 'code'),
    ('obj = (st.find_sample_paths("data", platform=p)', None, None, None, 'code'),
    ('       .load_samples(platform=p)', '1',
     ['Read10X,', 'CreateSeuratObject', 'per sample:', '{sample_id: object}'], SHARED, 'step'),
    ('       .remove_doublets_scdblfinder()', '2', ['scDblFinder,', 'per sample'], SHARED, 'step'),
    ('       .run_qc_report()["obj_filtered"]', '3', ['MAD outlier QC,', 'per sample'], SHARED, 'step'),
    ('       .remove_ambient_rna(raw)', 'opt', ['SoupX (optional line)'], SHARED, 'optional'),
    ('       .run_samples_integration(source="layer:counts")', '4–8',
     ['merge,', 'NormalizeData,', 'FindVariableFeatures,', 'ScaleData, RunPCA,', 'RunHarmony'],
     ['shared (one call,', 'Seurat-style', 'preprocessing + Harmony)'], 'step'),
    ('       .run_samples_clustering(method="seurat"))', '9–11',
     ['FindNeighbors,', 'FindClusters,', 'RunUMAP'],
     ['method="scanpy": scanpy', 'neighbors, Leiden, UMAP'], 'step'),
    ('cl = "seurat_louvain_res_0_5"', None, None, ['cl = "scanpy_leiden_res_0_5"'], 'code'),
    ('obj.find_all_markers(source="layer:lognorm", groupby=cl)', '12', ['FindAllMarkers'],
     ['method="scanpy":', 'rank_genes_groups'], 'step'),
    ('obj.prepare_umap(cell_type_column=cl).plot_umap()', 'plot', ['DimPlot'], SHARED, 'plot'),
    ('obj.methods_text()', '13', ['Methods paragraph', 'of all calls'], SHARED, 'step'),
]
# route cells drawn in monospace (code strings)
ROUTE_MONO = {'cl = "scanpy_leiden_res_0_5"'}

DOWN_TITLE = 'Downstream analyses of obj (methods or functions)'
DOWNSTREAM = [
    ('Trajectory', [('Monocle 2', 'run_monocle2_trajectory'),
                    ('Monocle 3', 'learn_monocle3_graph'),
                    ('Slingshot', 'run_slingshot'),
                    ('DPT', 'run_dpt')]),
    ('Velocity', [('scVelo', 'run_velocity'),
                  ('CellRank', 'run_cellrank_transition')]),
    ('Cell typing', [('SingleR', 'run_singler'),
                     ('inferCNV', 'run_infercnv')]),
    ('Cell-cell', [('CellChat', 'infer_cellchat_communication'),
                   ('NicheNet', 'run_nichenet')]),
    ('Pseudobulk DE', [('limma', 'run_bulk_limma'),
                       ('DESeq2', 'run_bulk_deseq2')])
]
# grid slot (column, position in column) of each downstream branch, in reading order
DOWN_SLOT = [(0, 0), (1, 0), (2, 0), (1, 1), (2, 1)]

CHECK = []
_R = {}


def new_figure(W, H):
    """Fresh figure with one inch-scaled axes; resets the text check list."""
    fig = plt.figure(figsize=(W, H))
    _R['fig'], _R['r'] = fig, fig.canvas.get_renderer()
    CHECK.clear()
    return fig


def set_axes(fig, W, H):
    fig.set_size_inches(W, H)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis('off')
    return ax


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


def finish(fig, ax, name, W, H, path):
    """Text overflow check (each text inside its extent), font-size report, save PNG at 600 dpi."""
    fig.canvas.draw()
    inv = ax.transData.inverted()
    bad = []
    for t, (bx0_, by0, bx1_, by1) in CHECK:
        (a0, b0), (c0, d0) = inv.transform(t.get_window_extent())
        if not (bx0_ + 0.02 <= a0 and c0 <= bx1_ - 0.02 and by0 + 0.01 <= b0 and d0 <= by1 - 0.01):
            bad.append((t.get_text()[:25], round(a0 - bx0_, 3), round(c0 - bx1_, 3), round(b0 - by0, 3),
                        round(d0 - by1, 3)))
    if bad:
        print(f'{name}: WARNING: text overflow:', len(bad), 'items')
        for tag, *dd in bad:
            print('  ', repr(tag), 'dx0, dx1, dy0, dy1 =', dd)
    else:
        print(f'{name}: overflow check OK (0 items outside their boxes)')
    sizes = sorted({t.get_fontsize() for t in ax.texts})
    print(f'{name}: {len(CHECK)} text items, {W}×{H:.2f} in ({W * 25.4:.1f}×{H * 25.4:.1f} mm); '
          f'font sizes {sizes}')
    fig.savefig(path, dpi=600)
    plt.close(fig)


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


def io_box(ax, x, y, w, h, data, accent, fill):
    """Inputs / Outputs: tinted title band, grouped bullet list."""
    ext = box(ax, x, y, w, h, fill, accent, lw=1.0, r=0.05)
    bar_h = 0.22
    ax.add_patch(FancyBboxPatch((x, y + h - bar_h), w, bar_h, boxstyle='round,pad=0,rounding_size=0.05',
                                fc=accent, ec='none', alpha=0.16, zorder=2))
    text(ax, ext, x + 0.08, y + h - bar_h / 2, data['title'],
         fontsize=FS_IO, fontweight='bold', color=accent, va='center')
    y_cursor = y + h - IO_TOP
    for gi, (group_title, items) in enumerate(data['groups']):
        if gi:
            y_cursor -= IO_GAP
        text(ax, ext, x + 0.08, y_cursor, group_title, fontsize=FS, fontweight='bold', color=INK, va='top')
        y_cursor -= IO_GRP
        for item in items:
            ax.add_patch(Circle((x + 0.12, y_cursor - 0.055), 0.014, fc=accent, ec='none', alpha=0.7, zorder=3))
            text(ax, ext, x + 0.17, y_cursor, item, fontsize=FS, color=INK2, va='top', linespacing=1.15)
            y_cursor -= LH * (item.count('\n') + 1) + 0.02
    return ext


def badge(ax, x, y, w, h, label, kind, c_sc, c_down):
    """Step number pill right of a chain line."""
    if kind == 'optional':
        e = box(ax, x, y, w, h, '#ffffff', c_sc, lw=0.7, r=h / 2, ls=(0, (2.0, 1.2)))
        text(ax, e, x + w / 2, y + h / 2, label, fontsize=FS, color=c_sc, ha='center', va='center',
             style='italic')
    else:
        c = c_down if kind == 'plot' else c_sc
        e = box(ax, x, y, w, h, c, c, lw=0.7, r=h / 2)
        text(ax, e, x + w / 2, y + h / 2, label, fontsize=FS, color='#ffffff', ha='center',
             va='center', fontweight='bold')
    return e


def draw_architecture(path):
    """Core (layer 0) on top of the middle stack, then layers 1-3 and the external base."""
    W = 7.09
    m = 0.04
    fig = new_figure(W, 6.0)
    c_sc = DOMAIN['single-cell'][0]
    c_down = DOMAIN['downstream'][0]

    # ---------------- horizontal layout
    bar_w, b_g = 0.30, 0.06
    vx, rx = m, W - m - bar_w                     # side bars span the whole figure height
    ix0, ix1 = vx + bar_w + b_g, rx - b_g         # inner area between the bars
    # inputs / outputs as narrow as their text allows, so the layer boxes get two item columns
    io_w = 0.10 + max(max(tw(d['title'], FS_IO, fontweight='bold') + 0.08,
                          *(tw(g, fontweight='bold') + 0.08 for g, _ in d['groups']),
                          *(tw(it, linespacing=1.15) + 0.17 for _, its in d['groups'] for it in its))
                      for d in (INPUTS, OUTPUTS))
    a_g = 0.12
    sx = ix0 + io_w + a_g                          # middle stack: core, layers 1-3, base
    sw = ix1 - io_w - a_g - sx

    # ---------------- vertical sizes
    dom_items0 = 0.30
    dom_rows = [(len(d[3]) + 1) // 2 for d in DOMAINS]
    dom_h = [dom_items0 + r * LH + 0.07 for r in dom_rows]
    n_core_lines = sum(s.count('\n') + 1 for s in CORE_ITEMS)
    code_lh = 0.135
    kh = 0.06 + (len(CODE_LINES) + 2) * code_lh + 0.10
    core_h = 0.30 + n_core_lines * LH + 0.04 + kh + 0.07
    base_h = 0.40
    gap = 0.07
    stack_h = core_h + sum(dom_h) + base_h + (len(DOMAINS) + 1) * gap
    arch_h = max(stack_h, io_height(INPUTS), io_height(OUTPUTS))
    H = round(2 * m + arch_h, 3)
    ax = set_axes(fig, W, H)

    top = H - m
    y_arch0 = top - arch_h
    yc = top - core_h                       # core box on top

    ext = box(ax, sx, yc, sw, core_h, SCTIDY_PALE, SCTIDY, lw=1.3)
    text(ax, ext, sx + 0.09, yc + core_h - 0.07, 'scTidy core (layer 0)',
         fontsize=FS_CORE, fontweight='bold', color=SCTIDY, va='top')
    text(ax, ext, sx + sw - 0.09, yc + core_h - 0.085, 'one object, chained calls',
         fontsize=FS, color=INK2, va='top', ha='right', style='italic')
    yy = yc + core_h - 0.30
    for s in CORE_ITEMS:
        text(ax, ext, sx + 0.09, yy, '•', fontsize=FS, color=INK, va='top')
        text(ax, ext, sx + 0.19, yy, s, fontsize=FS, color=INK, va='top', linespacing=1.15)
        yy -= LH * (s.count('\n') + 1)

    kx, kw = sx + 0.06, sw - 0.12
    ky = yc + 0.07
    kext = box(ax, kx, ky, kw, kh, '#ffffff', SCTIDY, lw=0.6, r=0.03)
    for i, s in enumerate(CODE_LINES):
        text(ax, kext, kx + 0.05, ky + kh - 0.06 - i * code_lh, s, fontsize=FS, family=MONO, color=INK, va='top')
    yl = ky + 0.06 + code_lh
    y_sep = ky + kh - 0.06 - len(CODE_LINES) * code_lh - 0.005
    ax.plot([kx + 0.05, kx + kw - 0.05], [y_sep] * 2, color=EDGE, lw=0.4, ls=(0, (2, 2)), zorder=3)
    text(ax, kext, kx + 0.05, yl, CODE_NOTE, fontsize=FS, color=INK2, va='bottom', style='italic')
    text(ax, kext, kx + 0.05, ky + 0.06, PIPE_LINE, fontsize=FS, family=MONO, color=INK2, va='bottom')

    # layers 1-3 under the core: title and layer on one line, icon top right, items in two columns
    yd = yc
    for (t, sub, kind, items), h, nrow in zip(DOMAINS, dom_h, dom_rows):
        yd -= gap + h
        c, light = DOMAIN[kind]
        ext = box(ax, sx, yd, sw, h, light, c, lw=1.0)
        text(ax, ext, sx + 0.09, yd + h - 0.07, t, fontsize=FS_H + 0.5, fontweight='bold',
                  color=INK, va='top')
        text(ax, ext, sx + 0.09 + tw(t, FS_H + 0.5, fontweight='bold') + 0.12, yd + h - 0.085, sub,
             fontsize=FS, color=INK2, va='top', style='italic')
        icon(ax, kind, sx + sw - 0.40, yd + h - 0.27, 0.32, 0.21, c)
        col2 = sx + 0.09 + max(tw(s) for s in items[:nrow]) + 0.22
        for i, s in enumerate(items):
            xx = sx + 0.09 if i < nrow else col2
            text(ax, ext, xx, yd + h - dom_items0 - (i % nrow) * LH, s, fontsize=FS, color=INK2, va='top')

    yb = yd - gap - base_h                  # external base at the bottom
    ext = box(ax, sx, yb, sw, base_h, '#ffffff', EDGE, lw=0.8, ls=(0, (3, 2)))
    text(ax, ext, sx + 0.1, yb + base_h - 0.07, BASE[0], fontsize=FS_H, fontweight='bold', color=INK2, va='top')
    text(ax, ext, sx + 0.1, yb + 0.07, BASE[1], fontsize=FS, color=INK2, va='bottom')

    for bx, (t, body) in zip((vx, rx), BARS):
        ext = box(ax, bx, y_arch0, bar_w, arch_h, BAR_FILL, BAR_EDGE, lw=0.8)
        cxm = bx + bar_w / 2
        text(ax, ext, cxm - 0.062, y_arch0 + arch_h / 2, t, fontsize=FS_H, fontweight='bold', color=INK,
             rotation=90, ha='center', va='center')
        text(ax, ext, cxm + 0.065, y_arch0 + arch_h / 2, body, fontsize=FS, color=INK2, rotation=90,
             ha='center', va='center')

    # inputs / outputs level with the core, the entry point of every object and chain
    ymid = yc + core_h / 2
    ih, oh = io_height(INPUTS), io_height(OUTPUTS)
    io_box(ax, ix0, top - ih, io_w, ih, INPUTS, c_sc, '#f3faf7')
    io_box(ax, ix1 - io_w, top - oh, io_w, oh, OUTPUTS, c_down, '#fcf5f9')
    arrow(ax, (ix0 + io_w, ymid), (sx, ymid))
    arrow(ax, (sx + sw, ymid), (ix1 - io_w, ymid))
    finish(fig, ax, 'architecture', W, H, path)


def route_cell(ax, ext, x, y_top, lines, route):
    """Route column cell: route-specific lines with a coloured side tick, or grey 'shared'."""
    if lines is None:
        return
    if lines[0].startswith('shared'):
        for j, s in enumerate(lines):
            text(ax, ext, x, y_top - j * LH, s, fontsize=FS, va='center', color=SHARED_GREY, style='italic')
        return
    c = ROUTE[route][0]
    ax.plot([x - 0.045] * 2, [y_top + 0.055, y_top - (len(lines) - 1) * LH - 0.055], color=c, lw=1.6,
            solid_capstyle='round', zorder=4)
    for j, s in enumerate(lines):
        mono = s in ROUTE_MONO
        text(ax, ext, x, y_top - j * LH, s, fontsize=FS, va='center', color=INK2,
             family=MONO if mono else None)


def draw_chain(path):
    """Single-cell chain: code | step | Seurat route (default) | scanpy route; downstream cards."""
    W = 8.0
    m = 0.04
    fig = new_figure(W, 8.0)
    c_sc = DOMAIN['single-cell'][0]
    c_down, l_down = DOMAIN['downstream']
    wx0, wx1 = m + 0.04, W - m - 0.04              # content of the workflow panel
    title_h = 0.30
    head_h, row_pad, chain_pad = 0.22, 0.035, 0.06
    rows_h = [max(1, len(r[2] or []), len(r[3] or [])) * LH + 2 * row_pad for r in CHAIN]
    code_h = head_h + sum(rows_h) + 2 * chain_pad
    hd_h, it_h, it_g, hd_g, cat_g = 0.20, 0.295, 0.025, 0.035, 0.10

    def cat_h(n):
        return hd_h + hd_g + n * it_h + (n - 1) * it_g

    ncol = 1 + max(c for c, _ in DOWN_SLOT)
    col_h = [0.0] * ncol
    for (c, _), (_, meths) in zip(DOWN_SLOT, DOWNSTREAM):
        col_h[c] += cat_h(len(meths)) + (cat_g if col_h[c] else 0)
    down_title_h, down_g = 0.30, 0.20
    down_h = max(col_h)
    work_h = 0.06 + title_h + code_h + down_g + down_title_h + down_h + 0.08
    H = round(2 * m + work_h, 3)
    ax = set_axes(fig, W, H)

    ext_all = box(ax, m, m, W - 2 * m, work_h, '#ffffff', c_sc, lw=0.8)
    y = m + work_h - 0.06
    text(ax, ext_all, wx0, y - title_h / 2, WORK_TITLE, fontsize=FS_IO, fontweight='bold', color=INK,
         va='center')
    y -= title_h

    # columns: code | step | Seurat route (default) | scanpy route
    code_w = max(tw(r[0], family=MONO) for r in CHAIN) + 0.13
    badge_w = max(tw(r[1], fontweight='bold') for r in CHAIN if r[1]) + 0.12
    cx0 = wx0
    bx0 = cx0 + code_w + 0.05
    sx0 = bx0 + badge_w + 0.07
    seu_need = max(tw(s) for r in CHAIN if r[2] for s in r[2])
    seu_need = max(seu_need, tw('Seurat route (default)', fontweight='bold'))
    px0 = sx0 + seu_need + 0.10
    pan_need = max(tw(s, family=MONO if s in ROUTE_MONO else None) for r in CHAIN if r[3] for s in r[3])
    if px0 + pan_need > wx1 - 0.02:
        print(f'chain: scanpy column short by {px0 + pan_need - wx1 + 0.02:.3f} in')
    y_code = y - code_h
    cext = box(ax, cx0, y_code, code_w, code_h, '#f7f8fa', EDGE, lw=0.7, r=0.04)
    bext = (bx0 - 0.02, y_code, sx0 - 0.04, y)
    sext = (sx0 - 0.02, y_code, px0 - 0.06, y)
    pext = (px0 - 0.02, y_code, wx1 + 0.02, y)
    yh = y - chain_pad - head_h / 2
    text(ax, cext, cx0 + 0.10, yh, 'code (runs as written)', fontsize=FS, color=INK2, va='center',
         fontweight='bold')
    text(ax, bext, bx0, yh, 'step', fontsize=FS, color=INK2, va='center', fontweight='bold')
    for xx, lab, e, route in ((sx0, 'Seurat route (default)', sext, 'seurat'),
                              (px0, 'scanpy route', pext, 'scanpy')):
        c = ROUTE[route][0]
        text(ax, e, xx, yh, lab, fontsize=FS, color=c, va='center', fontweight='bold')
        ax.plot([xx, xx + tw(lab, fontweight='bold')], [yh - 0.095] * 2, color=c, lw=1.2,
                solid_capstyle='butt', zorder=4)
    yr = y - chain_pad - head_h
    first = last = None
    for (code, step, seurat, scanpy, kind), rh in zip(CHAIN, rows_h):
        top_line = yr - row_pad - LH / 2
        colour = {'comment': '#8a8a8a', 'optional': INK2}.get(kind, INK)
        text(ax, cext, cx0 + 0.10, top_line, code, fontsize=FS, family=MONO, color=colour, va='center',
             style='italic' if kind in ('comment', 'optional') else 'normal')
        if step:
            badge(ax, bx0, top_line - 0.085, badge_w, 0.17, step, kind, c_sc, c_down)
            ax.plot([cx0 + 0.10 + tw(code, family=MONO) + 0.05, bx0 - 0.03], [top_line] * 2,
                    color='#c8c8c8', lw=0.5, ls=(0, (1, 1.5)), zorder=3)
        route_cell(ax, sext, sx0, top_line, seurat, 'seurat')
        route_cell(ax, pext, px0, top_line, scanpy, 'scanpy')
        if code.startswith('obj = ('):          # the spine marks the obj chain only
            first = top_line
        if first is not None and code.lstrip().startswith(('obj = (', '.')):
            last = top_line
        yr -= rh
    # chain spine: one call per line on the same object
    sxs = cx0 + 0.05
    ax.plot([sxs, sxs], [first + 0.06, last - 0.06], color=c_sc, lw=1.6, solid_capstyle='round', zorder=4)

    # downstream cards
    y = y_code - down_g
    arrow(ax, (cx0 + 0.9, y_code - 0.005), (cx0 + 0.9, y - 0.02), lw=0.7)
    text(ax, ext_all, cx0 + 1.0, y - 0.02 - down_title_h / 2 + 0.05, DOWN_TITLE, fontsize=FS_H,
         fontweight='bold', color=INK, va='center')
    y_dn_top = y - down_title_h
    down_cards(ax, wx0, wx1, y_dn_top, cat_g, hd_h, hd_g, it_h, it_g, c_down, l_down)
    finish(fig, ax, 'workflow_chain', W, H, path)


def down_cards(ax, x0, x1, y_top, cat_g, hd_h, hd_g, it_h, it_g, c_down, l_down):
    """Downstream categories in a column grid (DOWN_SLOT); method name over its scTidy call."""
    cols = sorted({c for c, _ in DOWN_SLOT})
    col_need = []
    for c in cols:
        ws = [max(tw(cat, fontweight='bold'), *(max(tw(mm), tw(f, family=MONO)) for mm, f in meths))
              for (cc, _), (cat, meths) in zip(DOWN_SLOT, DOWNSTREAM) if cc == c]
        col_need.append(max(ws) + 0.16)
    c_gap = 0.16
    spare = (x1 - x0 - sum(col_need) - (len(cols) - 1) * c_gap) / len(cols)
    col_x, x = [], x0
    for wneed in col_need:
        col_x.append((x, wneed + spare))
        x += wneed + spare + c_gap
    col_y = {c: y_top for c in cols}
    for (c, pos), (category, methods) in zip(DOWN_SLOT, DOWNSTREAM):
        x, bw = col_x[c]
        if pos:
            col_y[c] -= cat_g
        y_cat = col_y[c] - hd_h
        cat_ext = box(ax, x, y_cat, bw, hd_h, l_down, c_down, lw=0.8, r=0.03)
        text(ax, cat_ext, x + bw / 2, y_cat + hd_h / 2, category, fontsize=FS, fontweight='bold', color=INK,
             ha='center', va='center')
        y_m = y_cat - hd_g
        for method, func in methods:
            y_m -= it_h
            m_ext = box(ax, x, y_m, bw, it_h, '#ffffff', c_down, lw=0.5, r=0.02)
            text(ax, m_ext, x + bw / 2, y_m + it_h * 0.71, method, fontsize=FS, color=INK2, ha='center',
                 va='center')
            text(ax, m_ext, x + bw / 2, y_m + it_h * 0.29, func, fontsize=FS, family=MONO, color=INK2,
                 ha='center', va='center')
            y_m -= it_g
        col_y[c] = y_m + it_g
    return min(col_y.values())


def main(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    draw_architecture(out / 'architecture.png')
    draw_chain(out / 'workflow_chain.png')


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
