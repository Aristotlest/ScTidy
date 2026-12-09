"""README figure: the scTidy workflow from fq.gz to downstream analyses, with the Seurat and scanpy routes.

usage: python -I -B scripts/workflow_routes_figure.py docs/images/workflow_routes

Rows, top to bottom: upstream (fq.gz + platform to AnnData); the 13 steps one call at a time, in two
lanes (Seurat route, the default, and the scanpy route; a step both routes run the same way is one
green box across both lanes); the same 13 steps as 7 integrated calls; the spatial layer, which reuses
the single-cell steps with the same route choice and adds spatial-only calls; downstream analyses.
Palette, fonts and drawing helpers come from scripts/architecture_figure.py. Every function name is a
public scTidy call; no text below 8 pt. Each run prints a text overflow check. About 8.0 in wide.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import architecture_figure as af  # noqa: E402
from architecture_figure import (INK, INK2, SHARED_GREY, DOMAIN, ROUTE, MONO, FS, FS_H, LH,  # noqa: E402
                                 box, text, arrow, tw, new_figure, set_axes, finish, down_cards)

UP_TITLE = 'Upstream\nfq.gz →\nAnnData'
# (label, monospace); a list is a stack of alternatives
UP = [('fq.gz\n+ platform', False), ('run_omics_workflow', True),
      [('Cell Ranger / STARsolo', False), ('Space Ranger', False), ('SAW', False)],
      ('load_samples\n(platform=...)', True), ('AnnData', False)]

STEP_TITLE = 'Step by step\n13 calls'
LANES = [('Seurat\n(default)', 'seurat'), ('scanpy', 'scanpy')]
# (number, short label, Seurat lane, scanpy lane); None = shared by both routes
STEPS = [('1', 'load', None), ('2', 'doublets', None), ('3', 'QC', None),
         ('4', 'norm', ('LogNorm', 'log1p')), ('5', 'HVG', ('vst', 'disp.')),
         ('6', 'scale', ('ScaleData', 'scale')), ('7', 'PCA', None), ('8', 'Harmony', None),
         ('9', 'graph', ('SNN', 'kNN')), ('10', 'cluster', ('Louvain', 'Leiden')),
         ('11', 'UMAP', ('uwot', 'umap-\nlearn')), ('12', 'markers', ('FindAll\nMarkers', 'rank\ngenes')),
         ('13', 'Methods', None)]
STEP_NOTE = ('route switch: flavor= (4–6) or method= (9, 10, 12); 11: run_seurat_umap / run_scanpy_umap; '
             'defaults = Seurat')

INT_TITLE = 'Integrated\n7 calls'
# (call name wrapped at underscores, steps, route chips)
INTEG = [('load_\nsamples', '(1)', False), ('remove_\ndoublets_\nscdblfinder', '(2)', False),
         ('run_qc_\nreport', '(3)', False), ('run_samples_\nintegration', '(4–8)', False),
         ('run_samples_\nclustering', '(9–11)', True), ('find_all_\nmarkers', '(12)', True),
         ('methods_\ntext', '(13)', False)]
CHIPS = [('seurat*', 'seurat'), ('scanpy', 'scanpy')]
INT_NOTE = 'chips: method= choice (* default); green outline: one call shared by both routes'

SP_TITLE = 'Spatial layer\nsame routes'
# boxes: list of (line, monospace)
SP_BOXES = [
    [('load_samples /', True), ('read_sc_object', True), ('platform: visium,', False),
     ('visium_hd,', False), ('stereoseq', False)],
    [('no doublet /', False), ('SoupX step:', False), ('spots and bins', False), ('are not cells', False)],
    [('steps 3–12', False), ('as above,', False), ('Seurat (default)', False), ('or scanpy', False)],
]
SP_CALLS_TITLE = 'spatial-only calls'
# two columns; the one long name wraps at an underscore (indented continuation)
SP_CALLS = [['build_spatial_neighbors', 'spatial_autocorrelation', 'find_spatially_',
             '  variable_features'],
            ['build_banksy_matrix', 'build_niche_assay', 'run_rctd', 'plot_spatial']]

DOWN_TITLE = 'Downstream'


def centred_lines(ax, ext, xc, yc, lines, colour=INK):
    """Lines (label, monospace) centred on (xc, yc), one text per line."""
    n = len(lines)
    for i, (s, mono) in enumerate(lines):
        text(ax, ext, xc, yc + ((n - 1) / 2 - i) * LH, s, fontsize=FS, color=colour, ha='center',
             va='center', family=MONO if mono else None)


def main(out):
    W = 8.0
    m = 0.04
    fig = new_figure(W, 6.0)
    c_sc, l_sc = DOMAIN['single-cell']
    c_sp, l_sp = DOMAIN['spatial']
    c_down, l_down = DOMAIN['downstream']

    tx = m + 0.10                                  # row titles
    titles = (UP_TITLE, STEP_TITLE, INT_TITLE, SP_TITLE, DOWN_TITLE)
    x0 = tx + max(tw(t, FS_H, fontweight='bold', linespacing=1.1) for t in titles) + 0.12
    x1 = W - m - 0.08

    # ---------------- heights
    top_pad, bot_pad = 0.10, 0.08
    up_h = 0.62
    up_g = 0.26                                    # room for the AnnData -> step 1 connector
    hdr_h, lane_h, lane_g = 2 * LH + 0.06, 2 * LH + 0.08, 0.04
    step_h = hdr_h + 2 * lane_h + lane_g
    note_h = 0.22
    row_g = 0.16
    int_lines = max(s.count('\n') + 1 for s, _, _ in INTEG)
    chip_h, chip_g = 0.17, 0.05
    int_h = int_lines * LH + LH + chip_g + 2 * chip_h + 0.04 + 0.14
    sp_h = (1 + max(len(c) for c in SP_CALLS)) * LH + 0.16
    sp_h = max(sp_h, max(len(b) for b in SP_BOXES) * LH + 0.16)
    hd_h, it_h, it_g, hd_g, cat_g = 0.20, 0.295, 0.025, 0.035, 0.10
    col_h = {}
    for (c, _), (_, meths) in zip(af.DOWN_SLOT, af.DOWNSTREAM):
        col_h[c] = col_h.get(c, -cat_g) + cat_g + hd_h + hd_g + len(meths) * it_h + (len(meths) - 1) * it_g
    down_h = max(col_h.values())
    panel_h = (top_pad + up_h + up_g + step_h + note_h + row_g + int_h + note_h + row_g + sp_h + row_g
               + down_h + bot_pad)
    H = round(2 * m + panel_h, 3)
    ax = set_axes(fig, W, H)
    ext_all = box(ax, m, m, W - 2 * m, panel_h, '#ffffff', c_sc, lw=0.8)

    def row_title(y_top, h, s, va='center'):
        yy = y_top - h / 2 if va == 'center' else y_top
        text(ax, ext_all, tx, yy, s, fontsize=FS_H, fontweight='bold', color=INK, va=va, linespacing=1.1)

    # ---------------- a. upstream
    y = H - m - top_pad
    y_up = y - up_h
    row_title(y, up_h, UP_TITLE)
    agap = 0.24
    need = []
    for it in UP:
        items = it if isinstance(it, list) else [it]
        need.append(max(tw(s, family=MONO if mono else None, linespacing=1.15) for s, mono in items) + 0.16)
    spare = (x1 - x0 - sum(need) - (len(UP) - 1) * agap) / len(UP)
    x, up_exts = x0, []
    for it, wn in zip(UP, need):
        bw = wn + spare
        if isinstance(it, list):                   # stacked alternatives
            n, sg = len(it), 0.03                  # same top and bottom as the single boxes
            bh = (up_h - 0.10 - (n - 1) * sg) / n
            sub = []
            for j, (s, mono) in enumerate(it):
                by = y - 0.05 - (j + 1) * bh - j * sg
                e = box(ax, x, by, bw, bh, '#ffffff', c_sc, lw=0.6, r=0.02)
                text(ax, e, x + bw / 2, by + bh / 2, s, fontsize=FS, color=INK, ha='center', va='center',
                     family=MONO if mono else None)
                sub.append(e)
            up_exts.append(sub)
        else:
            s, mono = it
            e = box(ax, x, y_up + 0.05, bw, up_h - 0.10, '#ffffff', c_sc, lw=0.6, r=0.03)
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
    row_title(y_st, step_h, STEP_TITLE, va='top')
    sg = 0.03
    col_need = []
    for num, lab, lanes in STEPS:
        ws = [tw(num, fontweight='bold'), tw(lab)]
        ws += [tw('shared')] if lanes is None else [tw(s, linespacing=1.1) for s in lanes]
        col_need.append(max(ws) + 0.06)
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
                 ha='center', va='center', style='italic')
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
    y_note = y_l2 - lane_h - note_h / 2
    text(ax, (x0 - 0.03, y_note - note_h / 2, x1 + 0.03, y_note + note_h / 2), x0, y_note, STEP_NOTE,
         fontsize=FS, color=SHARED_GREY, va='center')

    # ---------------- c. integrated calls
    y_in = y_l2 - lane_h - note_h - row_g
    row_title(y_in, int_h, INT_TITLE)
    igap = 0.13
    chip_w = [tw(s, fontweight='bold') + 0.10 for s, _ in CHIPS]
    chips_w = max(chip_w)                          # chips stacked
    need = [max(tw(nm, family=MONO, linespacing=1.15), tw(st), chips_w if ch else 0) + 0.12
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
        block = n_txt * LH + (chip_g + 2 * chip_h + 0.04 if ch else 0)
        yy = y_ib + int_h / 2 + block / 2 - LH / 2
        for s in lines:
            text(ax, e, x + bw / 2, yy, s, fontsize=FS, family=MONO, color=INK, ha='center', va='center')
            yy -= LH
        text(ax, e, x + bw / 2, yy, st, fontsize=FS, color=INK2, ha='center', va='center')
        if ch:
            cy = yy - LH / 2 - chip_g - chip_h
            cx = x + bw / 2 - chips_w / 2
            for (s, route), cw in zip(CHIPS, [chips_w] * len(CHIPS)):
                c = ROUTE[route][0]
                ce = box(ax, cx, cy, cw, chip_h, c, c, lw=0.6, r=chip_h / 2)
                text(ax, ce, cx + cw / 2, cy + chip_h / 2, s, fontsize=FS, fontweight='bold', color='#ffffff',
                     ha='center', va='center')
                cy -= chip_h + 0.04
        int_exts.append(e)
        x += bw + igap
    for a, b in zip(int_exts, int_exts[1:]):
        arrow(ax, (a[2] + 0.01, (a[1] + a[3]) / 2), (b[0] - 0.01, (b[1] + b[3]) / 2), lw=0.7)
    y_note = y_ib - note_h / 2
    text(ax, (x0 - 0.03, y_note - note_h / 2, x1 + 0.03, y_note + note_h / 2), x0, y_note, INT_NOTE,
         fontsize=FS, color=SHARED_GREY, va='center')

    # ---------------- d. spatial layer
    y_sp = y_ib - note_h - row_g
    row_title(y_sp, sp_h, SP_TITLE)
    col_w = [max(tw(s, family=MONO) for s in col) for col in SP_CALLS]
    cgap = 0.18
    calls_w = sum(col_w) + cgap + 0.16
    need = [max(tw(s, family=MONO if mono else None) for s, mono in b) + 0.14 for b in SP_BOXES]
    spare = (x1 - x0 - calls_w - sum(need) - len(SP_BOXES) * igap) / len(SP_BOXES)
    if spare < 0:
        print(f'spatial: short by {-spare * len(SP_BOXES):.3f} in')
    x, sp_exts = x0, []
    y_sb = y_sp - sp_h
    for b, wn in zip(SP_BOXES, need):
        bw = wn + spare
        e = box(ax, x, y_sb, bw, sp_h, '#ffffff', c_sp, lw=0.8, r=0.03)
        centred_lines(ax, e, x + bw / 2, y_sb + sp_h / 2, b)
        sp_exts.append(e)
        x += bw + igap
    bw = x1 - x
    e = box(ax, x, y_sb, bw, sp_h, l_sp, c_sp, lw=0.8, r=0.03)
    sp_exts.append(e)
    yy = y_sb + sp_h - 0.08 - LH / 2
    text(ax, e, x + 0.08, yy, SP_CALLS_TITLE, fontsize=FS, fontweight='bold', color=INK, va='center')
    xx = x + 0.08
    for col, cw in zip(SP_CALLS, col_w):
        for i, s in enumerate(col):
            text(ax, e, xx, yy - (i + 1) * LH, s, fontsize=FS, family=MONO, color=INK, va='center')
        xx += cw + cgap
    for a, b in zip(sp_exts, sp_exts[1:]):
        arrow(ax, (a[2] + 0.01, (a[1] + a[3]) / 2), (b[0] - 0.01, (b[1] + b[3]) / 2), lw=0.7)

    # ---------------- e. downstream
    y_dn = y_sb - row_g
    row_title(y_dn, 0, DOWN_TITLE, va='top')
    down_cards(ax, x0, x1, y_dn, cat_g, hd_h, hd_g, it_h, it_g, c_down, l_down)

    # ---------------- connectors: AnnData -> step 1, -> integrated row, -> spatial row
    a = up_exts[-1][0]
    xa = (a[0] + a[2]) / 2
    ym = y_up + 0.05 - up_g / 2 - 0.025
    xs1 = step_cols[0][0] + step_cols[0][1] / 2
    ax.plot([xa, xa, xl], [a[1], ym, ym], color=INK2, lw=0.8, zorder=6)
    arrow(ax, (xs1, ym), (xs1, y_st + 0.005), lw=0.8)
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
