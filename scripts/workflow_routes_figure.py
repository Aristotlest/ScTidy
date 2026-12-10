"""README figure: the scTidy workflow from fq.gz to clusters and markers, with the Seurat and scanpy routes.

usage: python -I -B scripts/workflow_routes_figure.py docs/images/workflow_routes

Rows, top to bottom: the separate FASTQ module (fq.gz + platform to vendor count matrices, dashed;
step 1 equally reads count matrices the user already has); the 13 steps one call at a time, in two
lanes (Seurat route, the default, and the scanpy route; a step both routes run the same way is one
green box across both lanes); the same 13 steps as 7 integrated calls; the spatial layer, which reuses
the single-cell steps with the same route choice and adds spatial-only calls. A row between the
13 calls and the 7 calls shows the workflow chosen once with set_workflow, which every route=
left out follows. Downstream analyses
are drawn once, in workflow_chain.png (scripts/architecture_figure.py).
Palette, fonts and drawing helpers come from scripts/architecture_figure.py. Every function name is a
public scTidy call; no text below 8 pt. Each run prints a text overflow check. About 8.0 in wide.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from architecture_figure import (INK, INK2, SHARED_GREY, DOMAIN, ROUTE, MONO, FS, FS_H, LH,  # noqa: E402
                                 box, text, arrow, tw, new_figure, set_axes, finish)

UP_TITLE = 'FASTQ\nmodule\n(separate)'
# separate FASTQ module (dashed): it ends at the vendor outputs; step 1 reads those or count matrices
# the user already has. (label, monospace); a list is a stack of alternatives
UP = [('fq.gz\n+ platform', False), ('run_omics_workflow', True),
      [('Cell Ranger / STARsolo', False), ('Space Ranger', False), ('SAW', False)],
      ('vendor outputs\n(count matrices)', False)]
UP_LS = (0, (2.5, 1.5))                          # dashed outline, as the optional SoupX step
UP_NOTE = 'or existing count matrices (filtered; raw for SoupX)'

STEP_TITLE = 'Step by step\n13 calls'
LANES = [('Seurat\nroute', 'seurat'), ('scanpy\nroute', 'scanpy')]
# (number, short label, Seurat lane, scanpy lane); None = shared by both routes
STEPS = [('1', 'load', None), ('2', 'doublets', None), ('3', 'QC', None),
         ('4', 'norm', ('LogNorm', 'log1p')), ('5', 'HVG', ('vst', 'disp.')),
         ('6', 'scale', ('ScaleData', 'scale')), ('7', 'PCA', ('eigh', 'arpack')), ('8', 'Harmony', None),
         ('9', 'graph', ('SNN', 'kNN')), ('10', 'cluster', ('Leiden /\nLouvain', 'Leiden')),
         ('11', 'UMAP', ('uwot', 'umap-\nlearn')), ('12', 'markers', ('FindAll\nMarkers', 'rank\ngenes')),
         ('13', 'Methods', None)]
STEP_NOTE = ('route= on 4–7, 9, 10, 12; left out, it follows the workflow (next row); 11: run_seurat_umap / '
             'run_scanpy_umap')

WF_TITLE = 'Workflow\nset once'
# set_workflow choices: (lines (text, monospace), route colour); the last box is the usage note
WF_BOXES = [
    ([('"sctidy"', True), ('default', False), ('Seurat route,', False), ('Leiden (igraph)', False)], 'seurat'),
    ([('"seurat_default"', True), ('Seurat route,', False), ('Louvain', False), ('(FindClusters)', False)],
     'seurat'),
    ([('"scanpy_default"', True), ('scanpy route,', False), ('Leiden', False)], 'scanpy'),
]
WF_NOTE = [('obj.set_workflow(...)', True), ('after loading; route= on', False), ('a call wins; read_sc_object', False),
           ('sets it from earlier results', False)]

INT_TITLE = 'Integrated\n7 calls'
# (call name wrapped at underscores, steps, route chips)
INTEG = [('load_\nsamples', '(1)', False), ('remove_\ndoublets_\nscdblfinder', '(2)', False),
         ('run_qc_\nreport', '(3)', False), ('run_samples_\nintegration', '(4–8)', True),
         ('run_samples_\nclustering', '(9–11)', True), ('find_all_\nmarkers', '(12)', True),
         ('methods_\ntext', '(13)', False)]
CHIPS = [('seurat', 'seurat'), ('scanpy', 'scanpy')]
INT_NOTE = 'chips: route from the workflow (route= overrides); green outline: one call shared by both routes'

SP_TITLE = 'Spatial layer\nsame routes'
# boxes: list of (line, monospace)
SP_BOXES = [
    [('load_samples /', True), ('read_sc_object', True), ('platform: visium,', False),
     ('visium_hd,', False), ('stereoseq', False)],
    [('no doublet /', False), ('SoupX step:', False), ('spots and bins', False), ('are not cells', False)],
    [('steps 3–12', False), ('as above,', False), ('same workflow', False), ('and routes', False)],
]
SP_CALLS_TITLE = 'spatial-only calls'
# two columns; the one long name wraps at an underscore (indented continuation)
SP_CALLS = [['build_spatial_neighbors', 'spatial_autocorrelation', 'find_spatially_',
             '  variable_features'],
            ['build_banksy_matrix', 'build_niche_assay', 'run_rctd', 'plot_spatial']]

# Narrow layout (W < NARROW_W, e.g. 7.09 in = 180 mm for a journal page): same content and names,
# narrower title column, re-wrapped titles, boxes and the step note, rotated 'shared', tighter gaps.
NARROW_W = 7.5
NARROW_TITLES = {STEP_TITLE: 'Stepwise\n13 calls', SP_TITLE: 'Spatial\nlayer\nsame\nroutes',
                 WF_TITLE: 'Workflow\nset once'}
NARROW_STEP_NOTE = ('route= on 4–7, 9, 10, 12; left out, it follows obj.set_workflow(...) (next row);\n'
                    '11: run_seurat_umap / run_scanpy_umap')
# narrow: one line per workflow, no usage note (it is in the step note), one neutral chip per routed call
NARROW_WF_BOXES = [([('"sctidy" (default): Seurat, Leiden', False)], 'seurat'),
                   ([('"seurat_default": Seurat, Louvain', False)], 'seurat'),
                   ([('"scanpy_default": scanpy, Leiden', False)], 'scanpy')]
NARROW_CHIPS = [('workflow', None)]
NARROW_INT_NOTE = 'chip: route from the workflow (route= overrides); green outline: shared by both routes'
NARROW_SP_BOXES = [
    SP_BOXES[0],
    [('no doublet /', False), ('SoupX step:', False), ('spots and', False), ('bins are', False),
     ('not cells', False)],
    [('steps 3–12', False), ('as above,', False), ('same', False), ('workflow', False),
     ('and routes', False)],
]
# layout constants (in): README value, narrow value
LAYOUT = {
    'tx': (0.10, 0.07), 'title_g': (0.12, 0.10), 'x1_pad': (0.08, 0.06),
    'top_pad': (0.10, 0.07), 'bot_pad': (0.08, 0.06), 'row_g': (0.16, 0.10),
    'up_h': (0.62, 0.56), 'up_pad': (0.05, 0.03), 'up_sg': (0.03, 0.02), 'up_g': (0.26, 0.22),
    'up_wpad': (0.16, 0.12), 'agap': (0.24, 0.20),
    'hdr_pad': (0.06, 0.04), 'lane_pad': (0.08, 0.06), 'lane_g': (0.04, 0.03),
    'sg': (0.03, 0.02), 'col_pad': (0.06, 0.05),
    'note_pad': (0.22 - LH, 0.06), 'int_note_h': (0.22, 0.20),
    'igap': (0.13, 0.12), 'int_wpad': (0.12, 0.09), 'int_slack': (0.14, 0.08),
    'sp_hpad': (0.16, 0.12), 'sp_wpad': (0.14, 0.10), 'sp_gap': (0.13, 0.10),
    'cgap': (0.18, 0.12), 'calls_pad': (0.08, 0.07),
}



def centred_lines(ax, ext, xc, yc, lines, colour=INK):
    """Lines (label, monospace) centred on (xc, yc), one text per line."""
    n = len(lines)
    for i, (s, mono) in enumerate(lines):
        text(ax, ext, xc, yc + ((n - 1) / 2 - i) * LH, s, fontsize=FS, color=colour, ha='center',
             va='center', family=MONO if mono else None)


def main(out, W=8.0):
    """Draw at width W in (8.0 for the README; 7.09 = 180 mm for a journal page)."""
    m = 0.04
    narrow = W < NARROW_W
    L = {k: v[narrow] for k, v in LAYOUT.items()}
    step_note = NARROW_STEP_NOTE if narrow else STEP_NOTE
    sp_boxes = NARROW_SP_BOXES if narrow else SP_BOXES
    wf_boxes, wf_note = (NARROW_WF_BOXES, []) if narrow else (WF_BOXES, WF_NOTE)
    chips = NARROW_CHIPS if narrow else CHIPS
    int_note = NARROW_INT_NOTE if narrow else INT_NOTE
    fig = new_figure(W, 6.0)
    c_sc, l_sc = DOMAIN['single-cell']
    c_sp, l_sp = DOMAIN['spatial']

    tx = m + L['tx']                               # row titles
    titles = [NARROW_TITLES.get(t, t) if narrow else t
              for t in (UP_TITLE, STEP_TITLE, WF_TITLE, INT_TITLE, SP_TITLE)]
    up_title, step_title, wf_title, int_title, sp_title = titles
    x0 = tx + max(tw(t, FS_H, fontweight='bold', linespacing=1.1) for t in titles) + L['title_g']
    x1 = W - m - L['x1_pad']

    # ---------------- heights
    top_pad, bot_pad = L['top_pad'], L['bot_pad']
    up_h, up_pad = L['up_h'], L['up_pad']
    up_g = L['up_g']                               # room for the AnnData -> step 1 connector
    hdr_h, lane_h, lane_g = 2 * LH + L['hdr_pad'], 2 * LH + L['lane_pad'], L['lane_g']
    step_h = hdr_h + 2 * lane_h + lane_g
    step_note_h = (step_note.count('\n') + 1) * LH + L['note_pad']
    note_h = L['int_note_h']
    row_g = L['row_g']
    int_lines = max(s.count('\n') + 1 for s, _, _ in INTEG)
    chip_h, chip_g = 0.17, 0.05
    int_h = int_lines * LH + LH + chip_g + len(chips) * chip_h + 0.04 * (len(chips) - 1) + 0.04 + L['int_slack']
    sp_h = (1 + max(len(c) for c in SP_CALLS)) * LH + L['sp_hpad']
    sp_h = max(sp_h, max(len(b) for b in sp_boxes) * LH + L['sp_hpad'])
    wf_h = max(len(b) for b, _ in wf_boxes + [(wf_note, None)]) * LH + L['sp_hpad']
    panel_h = (top_pad + up_h + up_g + step_h + step_note_h + row_g + wf_h + row_g + int_h + note_h + row_g
               + sp_h + bot_pad)
    H = round(2 * m + panel_h, 3)
    ax = set_axes(fig, W, H)
    ext_all = box(ax, m, m, W - 2 * m, panel_h, '#ffffff', c_sc, lw=0.8)

    def row_title(y_top, h, s, va='center'):
        yy = y_top - h / 2 if va == 'center' else y_top
        text(ax, ext_all, tx, yy, s, fontsize=FS_H, fontweight='bold', color=INK, va=va, linespacing=1.1)

    # ---------------- a. upstream
    y = H - m - top_pad
    y_up = y - up_h
    row_title(y, up_h, up_title)
    agap = L['agap']
    need = []
    for it in UP:
        items = it if isinstance(it, list) else [it]
        need.append(max(tw(s, family=MONO if mono else None, linespacing=1.15) for s, mono in items)
                    + L['up_wpad'])
    spare = (x1 - x0 - sum(need) - (len(UP) - 1) * agap) / len(UP)
    if spare < 0:
        print(f'upstream: short by {-spare * len(UP):.3f} in')
    x, up_exts = x0, []
    for it, wn in zip(UP, need):
        bw = wn + spare
        if isinstance(it, list):                   # stacked alternatives
            n, sg = len(it), L['up_sg']            # same top and bottom as the single boxes
            bh = (up_h - 2 * up_pad - (n - 1) * sg) / n
            sub = []
            for j, (s, mono) in enumerate(it):
                by = y - up_pad - (j + 1) * bh - j * sg
                e = box(ax, x, by, bw, bh, '#ffffff', c_sc, lw=0.6, r=0.02, ls=UP_LS)
                text(ax, e, x + bw / 2, by + bh / 2, s, fontsize=FS, color=INK, ha='center', va='center',
                     family=MONO if mono else None)
                sub.append(e)
            up_exts.append(sub)
        else:
            s, mono = it
            e = box(ax, x, y_up + up_pad, bw, up_h - 2 * up_pad, '#ffffff', c_sc, lw=0.6, r=0.03,
                    ls=UP_LS)
            text(ax, e, x + bw / 2, y_up + up_h / 2, s, fontsize=FS, color=INK, ha='center', va='center',
                 family=MONO if mono else None, linespacing=1.15)
            up_exts.append([e])
        x += bw + agap
    for a, b in zip(up_exts, up_exts[1:]):
        for ea in a:
            for eb in b:
                arrow(ax, (ea[2] + 0.01, (ea[1] + ea[3]) / 2), (eb[0] - 0.01, (eb[1] + eb[3]) / 2), lw=0.7)

    # ---------------- b. step by step, two lanes
    y_st = y_up - up_g
    row_title(y_st, step_h, step_title, va='top')
    sg = L['sg']
    col_need = []
    for num, lab, lanes in STEPS:
        ws = [tw(num, fontweight='bold'), tw(lab)]
        if lanes is not None:
            ws += [tw(s, linespacing=1.1) for s in lanes]
        elif not narrow:                           # narrow: 'shared' is rotated, no width needed
            ws += [tw('shared')]
        col_need.append(max(ws) + L['col_pad'])
    spare = (x1 - x0 - sum(col_need) - (len(STEPS) - 1) * sg) / len(STEPS)
    if spare < 0:
        print(f'steps: short by {-spare * len(STEPS):.3f} in')
    y_l1 = y_st - hdr_h                            # top of the Seurat lane
    y_l2 = y_l1 - lane_h - lane_g                  # top of the scanpy lane
    x, step_cols = x0, []
    for (num, lab, lanes), wn in zip(STEPS, col_need):
        bw = wn + spare
        hext = (x - sg / 2, y_l1, x + bw + sg / 2, y_st + 0.02)
        text(ax, hext, x + bw / 2, y_st - 0.02, num, fontsize=FS, fontweight='bold', color=INK,
             ha='center', va='top')
        text(ax, hext, x + bw / 2, y_st - 0.02 - LH, lab, fontsize=FS, color=INK2, ha='center', va='top')
        if lanes is None:
            e = box(ax, x, y_l2 - lane_h, bw, 2 * lane_h + lane_g, l_sc, c_sc, lw=0.8, r=0.03)
            text(ax, e, x + bw / 2, y_l2 + lane_g / 2, 'shared', fontsize=FS, color=SHARED_GREY,
                 ha='center', va='center', style='italic', rotation=90 if narrow else 0)
        else:
            for s, (yt, (_, route)) in zip(lanes, zip((y_l1, y_l2), LANES)):
                c, light = ROUTE[route]
                e = box(ax, x, yt - lane_h, bw, lane_h, light, c, lw=0.8, r=0.03)
                text(ax, e, x + bw / 2, yt - lane_h / 2, s, fontsize=FS, color=INK, ha='center',
                     va='center', linespacing=1.1)
        step_cols.append((x, bw))
        x += bw + sg
    xl = x0 - 0.05                                 # vertical connector into rows c and d
    for (lab, route), yt in zip(LANES, (y_l1, y_l2)):
        text(ax, (tx - 0.02, yt - lane_h, xl - 0.02, yt), xl - 0.06, yt - lane_h / 2, lab, fontsize=FS,
             fontweight='bold', color=ROUTE[route][0], ha='right', va='center', linespacing=1.1)
    y_note = y_l2 - lane_h - step_note_h / 2
    text(ax, (x0 - 0.03, y_note - step_note_h / 2, x1 + 0.03, y_note + step_note_h / 2), x0, y_note,
         step_note, fontsize=FS, color=SHARED_GREY, va='center')

    # ---------------- workflow choice (set_workflow), shared by the rows above and below
    y_wf = y_l2 - lane_h - step_note_h - row_g
    row_title(y_wf, wf_h, wf_title)
    wgap = L['sp_gap']
    need = [max(tw(t, family=MONO if mono else None) for t, mono in b) + L['sp_wpad'] for b, _ in wf_boxes]
    note_w = (max(tw(t, family=MONO if mono else None) for t, mono in wf_note) + L['sp_wpad']) if wf_note else -wgap
    spare = (x1 - x0 - sum(need) - note_w - len(wf_boxes) * wgap) / len(wf_boxes)
    if spare < 0:
        print(f'workflow: short by {-spare * len(wf_boxes):.3f} in')
    x = x0
    for (b, route), wn in zip(wf_boxes, need):
        bw = wn + spare
        c, light = ROUTE[route]
        e = box(ax, x, y_wf - wf_h, bw, wf_h, light, c, lw=0.8, r=0.03)
        centred_lines(ax, e, x + bw / 2, y_wf - wf_h / 2, b)
        x += bw + wgap
    e = (x - 0.02, y_wf - wf_h, x1 + 0.03, y_wf)
    for i, (t, mono) in enumerate(wf_note):
        text(ax, e, x, y_wf - wf_h / 2 + ((len(wf_note) - 1) / 2 - i) * LH, t, fontsize=FS,
             color=INK if mono else SHARED_GREY, va='center', family=MONO if mono else None)

    # ---------------- c. integrated calls
    y_in = y_wf - wf_h - row_g
    row_title(y_in, int_h, int_title)
    igap = L['igap']
    chip_w = [tw(s, fontweight='bold') + 0.10 for s, _ in chips]
    chips_w = max(chip_w)                          # chips stacked
    need = [max(tw(nm, family=MONO, linespacing=1.15), tw(st), chips_w if ch else 0) + L['int_wpad']
            for nm, st, ch in INTEG]
    spare = (x1 - x0 - sum(need) - (len(INTEG) - 1) * igap) / len(INTEG)
    if spare < 0:
        print(f'integrated: short by {-spare * len(INTEG):.3f} in')
    x, int_exts = x0, []
    y_ib = y_in - int_h
    for (nm, st, ch), wn in zip(INTEG, need):
        bw = wn + spare
        e = box(ax, x, y_ib, bw, int_h, '#ffffff', c_sc, lw=0.8, r=0.03)
        lines = nm.split('\n')
        n_txt = len(lines) + 1
        block = n_txt * LH + (chip_g + len(chips) * chip_h + 0.04 * (len(chips) - 1) if ch else 0)
        yy = y_ib + int_h / 2 + block / 2 - LH / 2
        for s in lines:
            text(ax, e, x + bw / 2, yy, s, fontsize=FS, family=MONO, color=INK, ha='center', va='center')
            yy -= LH
        text(ax, e, x + bw / 2, yy, st, fontsize=FS, color=INK2, ha='center', va='center')
        if ch:
            cy = yy - LH / 2 - chip_g - chip_h
            cx = x + bw / 2 - chips_w / 2
            for (s, route), cw in zip(chips, [chips_w] * len(chips)):
                c = ROUTE[route][0] if route else INK2
                ce = box(ax, cx, cy, cw, chip_h, c, c, lw=0.6, r=chip_h / 2)
                text(ax, ce, cx + cw / 2, cy + chip_h / 2, s, fontsize=FS, fontweight='bold', color='#ffffff',
                     ha='center', va='center')
                cy -= chip_h + 0.04
        int_exts.append(e)
        x += bw + igap
    for a, b in zip(int_exts, int_exts[1:]):
        arrow(ax, (a[2] + 0.01, (a[1] + a[3]) / 2), (b[0] - 0.01, (b[1] + b[3]) / 2), lw=0.7)
    y_note = y_ib - note_h / 2
    text(ax, (x0 - 0.03, y_note - note_h / 2, x1 + 0.03, y_note + note_h / 2), x0, y_note, int_note,
         fontsize=FS, color=SHARED_GREY, va='center')

    # ---------------- d. spatial layer
    y_sp = y_ib - note_h - row_g
    row_title(y_sp, sp_h, sp_title)
    col_w = [max(tw(s, family=MONO) for s in col) for col in SP_CALLS]
    cgap, cpad, sp_gap = L['cgap'], L['calls_pad'], L['sp_gap']
    calls_w = sum(col_w) + cgap + 2 * cpad
    need = [max(tw(s, family=MONO if mono else None) for s, mono in b) + L['sp_wpad'] for b in sp_boxes]
    spare = (x1 - x0 - calls_w - sum(need) - len(sp_boxes) * sp_gap) / len(sp_boxes)
    if spare < 0:
        print(f'spatial: short by {-spare * len(sp_boxes):.3f} in')
    x, sp_exts = x0, []
    y_sb = y_sp - sp_h
    for b, wn in zip(sp_boxes, need):
        bw = wn + spare
        e = box(ax, x, y_sb, bw, sp_h, '#ffffff', c_sp, lw=0.8, r=0.03)
        centred_lines(ax, e, x + bw / 2, y_sb + sp_h / 2, b)
        sp_exts.append(e)
        x += bw + sp_gap
    bw = x1 - x
    e = box(ax, x, y_sb, bw, sp_h, l_sp, c_sp, lw=0.8, r=0.03)
    sp_exts.append(e)
    yy = y_sb + sp_h - 0.08 - LH / 2
    text(ax, e, x + cpad, yy, SP_CALLS_TITLE, fontsize=FS, fontweight='bold', color=INK, va='center')
    xx = x + cpad
    for col, cw in zip(SP_CALLS, col_w):
        for i, s in enumerate(col):
            text(ax, e, xx, yy - (i + 1) * LH, s, fontsize=FS, family=MONO, color=INK, va='center')
        xx += cw + cgap
    for a, b in zip(sp_exts, sp_exts[1:]):
        arrow(ax, (a[2] + 0.01, (a[1] + a[3]) / 2), (b[0] - 0.01, (b[1] + b[3]) / 2), lw=0.7)

    # ---------------- connectors: vendor outputs (dashed drop) or existing count matrices -> step 1,
    # -> integrated row, -> spatial row
    a = up_exts[-1][0]
    xa = (a[0] + a[2]) / 2
    ym = y_up + up_pad - up_g / 2 - 0.025
    xs1 = step_cols[0][0] + step_cols[0][1] / 2
    ax.plot([xa, xa], [a[1], ym], color=INK2, lw=0.8, ls=UP_LS, zorder=6)
    ax.plot([xa, xl], [ym, ym], color=INK2, lw=0.8, zorder=6)
    arrow(ax, (xs1, ym), (xs1, y_st + 0.005), lw=0.8)
    xn = xs1 + 0.16                                # label on the line, the line hidden behind it
    text(ax, (xn - 0.05, y_st, xa - 0.05, a[1]), xn, ym, UP_NOTE, fontsize=FS, color=INK2, ha='left',
         va='center', zorder=7, bbox=dict(fc='#ffffff', ec='none', pad=1.0))
    yi = (int_exts[0][1] + int_exts[0][3]) / 2
    ys = (sp_exts[0][1] + sp_exts[0][3]) / 2
    ax.plot([xl, xl], [ym, ys], color=INK2, lw=0.8, zorder=6)
    arrow(ax, (xl, yi), (int_exts[0][0] - 0.005, yi), lw=0.8)
    arrow(ax, (xl, ys), (sp_exts[0][0] - 0.005, ys), lw=0.8)

    finish(fig, ax, 'workflow_routes', W, H, f'{out}.png')


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
