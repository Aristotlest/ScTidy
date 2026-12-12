"""R ggplot2/scales colour and label-ordering rules for the Seurat plot ports.

Private, pure-Python helpers (no R at runtime), checked against R by
tests/plotting/test_seurat_umap_dotplot_r_oracle.py:

- ``r_colour_ramp``: ``scales::colour_ramp`` (used by ``pal_gradient_n`` /
  ``pal_seq_gradient``, i.e. ggplot2 ``scale_colour_gradient(n)``): linear
  interpolation in CIE Lab with farver's sRGB <-> XYZ <-> Lab conversion (D65,
  2-degree white reference) and round-half-even 8-bit encoding.
- ``R_VIRIDIS_256``: the 256 colours of ``scales::viridis_pal()(256)``
  (viridisLite 0.4.2; constants, alpha FF dropped as colour_ramp does);
  ``R_PLASMA_256`` is the option "C" (plasma) table used by monocle3 plot_cells.
- ``scale_color_r_gradientn``: a plotnine gradientn colour scale whose palette
  is ``r_colour_ramp`` instead of mizani's RGB interpolation, and whose
  rescaler is ``r_rescale`` (``scales::rescale`` arithmetic).
- ``r_hue_pal``: ``scales::hue_pal()(n)``, i.e. farver's polar-Luv ("hcl")
  encoding (mizani's hue_pal differs by one 8-bit step for some n).
- ``icu_numeric_sort``: ``stringr::str_sort(x, numeric = TRUE)`` (ICU, locale
  "en", default tertiary strength, stable for collation ties), exact for
  printable ASCII and CJK Unified Ideographs (radical-stroke table in
  ``_utils/icu_han_order.py``); other characters use a warned codepoint fallback.
- ``r_hcl_colors``: ``grDevices::hcl.colors(n, "Dark 3")`` (qualitative;
  grDevices' own polar-Luv C conversion, not farver's) and
  ``r_color_ramp_palette``: ``grDevices::colorRampPalette(colors)(n)``
  (linear RGB interpolation); both checked by
  tests/plotting/test_expression_violin_r_oracle.py.
- ``r_hcl_pal_colors``: ``grDevices::hcl.colors(n, palette)`` for every
  ``hcl.pals()`` palette (``R_HCL_PALS``), ``r_gradient_n_pal`` /
  ``scale_fill_r_gradientn``: ``scales::pal_gradient_n(colours, values)`` as
  used by ggplot2 ``scale_fill_gradientn``; ``r_col2hex``: ``col2rgb`` colour
  parsing with the full ``grDevices::colors()`` table (``R_COLOURS_HEX``);
  checked by tests/regulon/test_pyscenic_plots_r_oracle.py.
"""
import numpy as np

__all__ = ['r_colour_ramp', 'r_rescale', 'R_VIRIDIS_256', 'scale_color_r_gradientn', 'icu_numeric_sort',
           'R_GREY50', 'R_PLASMA_256', 'r_hue_pal', 'r_hcl_colors', 'r_color_ramp_palette',
           'R_HCL_PALS', 'r_hcl_pal_colors', 'r_gradient_n_pal', 'scale_fill_r_gradientn',
           'R_COLOURS_HEX', 'r_col2hex', 'R_BREWER_BLUES_5', 'R_BREWER_REDS_5', 'r_seq_length_out',
           'r_hue_pal_cl', 'r_alpha']

R_GREY50 = '#7F7F7F'   # ggplot2 continuous na.value "grey50"

R_VIRIDIS_256 = tuple('#' + x for x in '''
    440154 440256 450457 450559 46075A 46085C 460A5D 460B5E 470D60 470E61 471063 471164
    471365 481467 481668 481769 48186A 481A6C 481B6D 481C6E 481D6F 481F70 482071 482173
    482374 482475 482576 482677 482878 482979 472A7A 472C7A 472D7B 472E7C 472F7D 46307E
    46327E 46337F 463480 453581 453781 453882 443983 443A83 443B84 433D84 433E85 423F85
    424086 424186 414287 414487 404588 404688 3F4788 3F4889 3E4989 3E4A89 3E4C8A 3D4D8A
    3D4E8A 3C4F8A 3C508B 3B518B 3B528B 3A538B 3A548C 39558C 39568C 38588C 38598C 375A8C
    375B8D 365C8D 365D8D 355E8D 355F8D 34608D 34618D 33628D 33638D 32648E 32658E 31668E
    31678E 31688E 30698E 306A8E 2F6B8E 2F6C8E 2E6D8E 2E6E8E 2E6F8E 2D708E 2D718E 2C718E
    2C728E 2C738E 2B748E 2B758E 2A768E 2A778E 2A788E 29798E 297A8E 297B8E 287C8E 287D8E
    277E8E 277F8E 27808E 26818E 26828E 26828E 25838E 25848E 25858E 24868E 24878E 23888E
    23898E 238A8D 228B8D 228C8D 228D8D 218E8D 218F8D 21908D 21918C 20928C 20928C 20938C
    1F948C 1F958B 1F968B 1F978B 1F988B 1F998A 1F9A8A 1E9B8A 1E9C89 1E9D89 1F9E89 1F9F88
    1FA088 1FA188 1FA187 1FA287 20A386 20A486 21A585 21A685 22A785 22A884 23A983 24AA83
    25AB82 25AC82 26AD81 27AD81 28AE80 29AF7F 2AB07F 2CB17E 2DB27D 2EB37C 2FB47C 31B57B
    32B67A 34B679 35B779 37B878 38B977 3ABA76 3BBB75 3DBC74 3FBC73 40BD72 42BE71 44BF70
    46C06F 48C16E 4AC16D 4CC26C 4EC36B 50C46A 52C569 54C568 56C667 58C765 5AC864 5CC863
    5EC962 60CA60 63CB5F 65CB5E 67CC5C 69CD5B 6CCD5A 6ECE58 70CF57 73D056 75D054 77D153
    7AD151 7CD250 7FD34E 81D34D 84D44B 86D549 89D548 8BD646 8ED645 90D743 93D741 95D840
    98D83E 9BD93C 9DD93B A0DA39 A2DA37 A5DB36 A8DB34 AADC32 ADDC30 B0DD2F B2DD2D B5DE2B
    B8DE29 BADE28 BDDF26 C0DF25 C2DF23 C5E021 C8E020 CAE11F CDE11D D0E11C D2E21B D5E21A
    D8E219 DAE319 DDE318 DFE318 E2E418 E5E419 E7E419 EAE51A ECE51B EFE51C F1E51D F4E61E
    F6E620 F8E621 FBE723 FDE725
'''.split())
assert len(R_VIRIDIS_256) == 256

# scales/viridis ``viridis_pal(option = "C")(256)`` i.e. ``viridisLite::viridis(256, option = "C")``
# (plasma; viridisLite 0.4.2; used by viridis::scale_color_viridis(option = "C") in monocle3 plot_cells).
R_PLASMA_256 = tuple('#' + x for x in '''
    0D0887 100788 130789 16078A 19068C 1B068D 1D068E 20068F 220690 240691 260591 280592
    2A0593 2C0594 2E0595 2F0596 310597 330597 350498 370499 38049A 3A049A 3C049B 3E049C
    3F049C 41049D 43039E 44039E 46039F 48039F 4903A0 4B03A1 4C02A1 4E02A2 5002A2 5102A3
    5302A3 5502A4 5601A4 5801A4 5901A5 5B01A5 5C01A6 5E01A6 6001A6 6100A7 6300A7 6400A7
    6600A7 6700A8 6900A8 6A00A8 6C00A8 6E00A8 6F00A8 7100A8 7201A8 7401A8 7501A8 7701A8
    7801A8 7A02A8 7B02A8 7D03A8 7E03A8 8004A8 8104A7 8305A7 8405A7 8606A6 8707A6 8808A6
    8A09A5 8B0AA5 8D0BA5 8E0CA4 8F0DA4 910EA3 920FA3 9410A2 9511A1 9613A1 9814A0 99159F
    9A169F 9C179E 9D189D 9E199D A01A9C A11B9B A21D9A A31E9A A51F99 A62098 A72197 A82296
    AA2395 AB2494 AC2694 AD2793 AE2892 B02991 B12A90 B22B8F B32C8E B42E8D B52F8C B6308B
    B7318A B83289 BA3388 BB3488 BC3587 BD3786 BE3885 BF3984 C03A83 C13B82 C23C81 C33D80
    C43E7F C5407E C6417D C7427C C8437B C9447A CA457A CB4679 CC4778 CC4977 CD4A76 CE4B75
    CF4C74 D04D73 D14E72 D24F71 D35171 D45270 D5536F D5546E D6556D D7566C D8576B D9586A
    DA5A6A DA5B69 DB5C68 DC5D67 DD5E66 DE5F65 DE6164 DF6263 E06363 E16462 E26561 E26660
    E3685F E4695E E56A5D E56B5D E66C5C E76E5B E76F5A E87059 E97158 E97257 EA7457 EB7556
    EB7655 EC7754 ED7953 ED7A52 EE7B51 EF7C51 EF7E50 F07F4F F0804E F1814D F1834C F2844B
    F3854B F3874A F48849 F48948 F58B47 F58C46 F68D45 F68F44 F79044 F79143 F79342 F89441
    F89540 F9973F F9983E F99A3E FA9B3D FA9C3C FA9E3B FB9F3A FBA139 FBA238 FCA338 FCA537
    FCA636 FCA835 FCA934 FDAB33 FDAC33 FDAE32 FDAF31 FDB130 FDB22F FDB42F FDB52E FEB72D
    FEB82C FEBA2C FEBB2B FEBD2A FEBE2A FEC029 FDC229 FDC328 FDC527 FDC627 FDC827 FDCA26
    FDCB26 FCCD25 FCCE25 FCD025 FCD225 FBD324 FBD524 FBD724 FAD824 FADA24 F9DC24 F9DD25
    F8DF25 F8E125 F7E225 F7E425 F6E626 F6E826 F5E926 F5EB27 F4ED27 F3EE27 F3F027 F2F227
    F1F426 F1F525 F0F724 F0F921
'''.split())
assert len(R_PLASMA_256) == 256

# farver white_references[["2"]]$D65 chromaticity -> tristimulus (farver:::as_white_ref)
_WX, _WY = 0.31271, 0.32902
_WHITE = (100. / _WY * _WX, 100., 100. / _WY * (1. - (_WX + _WY)))


def _rgb255(colors):
    """Colour specs -> (n, 3) float 0..255 channels; alpha must be opaque."""
    from matplotlib.colors import to_rgba
    out = []
    for c in colors:
        if isinstance(c, str) and c.startswith('#') and len(c) in (7, 9):
            ints = [int(c[i:i + 2], 16) for i in range(1, len(c), 2)]
            if len(ints) == 4 and ints[3] != 255:
                raise ValueError('semi-transparent gradient colours are not supported')
            out.append(ints[:3])
            continue
        r, g, b, a = to_rgba(c)
        if a != 1:
            raise ValueError('semi-transparent gradient colours are not supported')
        out.append([round(r * 255), round(g * 255), round(b * 255)])
    return np.asarray(out, dtype=float)


def _rgb_to_lab(rgb):
    v = rgb / 255.
    v = np.where(v > 0.04045, ((v + 0.055) / 1.055) ** 2.4, v / 12.92) * 100.
    r, g, b = v[:, 0], v[:, 1], v[:, 2]
    x = r * 0.4124564 + g * 0.3575761 + b * 0.1804375
    y = r * 0.2126729 + g * 0.7151522 + b * 0.0721750
    z = r * 0.0193339 + g * 0.1191920 + b * 0.9503041
    t = np.stack([x / _WHITE[0], y / _WHITE[1], z / _WHITE[2]], axis=1)
    t = np.where(t > 0.008856, np.cbrt(t), 7.787 * t + 16. / 116.)
    return np.stack([116. * t[:, 1] - 16., 500. * (t[:, 0] - t[:, 1]),
                     200. * (t[:, 1] - t[:, 2])], axis=1)


def _lab_to_hex(lab):
    y = (lab[:, 0] + 16.) / 116.
    x = lab[:, 1] / 500. + y
    z = y - lab[:, 2] / 200.
    xyz = []
    for v, w in ((x, _WHITE[0]), (y, _WHITE[1]), (z, _WHITE[2])):
        v3 = v * v * v
        xyz.append(np.where(v3 > 0.008856, v3, (v - 16. / 116.) / 7.787) * w)
    return _xyz_to_hex(np.stack(xyz, axis=1))


def _xyz_to_hex(xyz):
    """farver XYZ (0..100) -> sRGB hex, cap0255(double2int) encoding."""
    x, y, z = xyz[:, 0] / 100., xyz[:, 1] / 100., xyz[:, 2] / 100.
    rgb = np.stack([x * 3.2404542 + y * -1.5371385 + z * -0.4985314,
                    x * -0.9692660 + y * 1.8760108 + z * 0.0415560,
                    x * 0.0556434 + y * -0.2040259 + z * 1.0572252], axis=1)
    with np.errstate(invalid='ignore'):
        rgb = np.where(rgb > 0.0031308, 1.055 * np.abs(rgb) ** (1 / 2.4) - 0.055, 12.92 * rgb) * 255.
    out = []
    for row in rgb:
        if not np.isfinite(row).all():
            out.append(None)
            continue
        r, g, b = (int(min(max(np.rint(c), 0), 255)) for c in row)   # farver cap0255(double2int)
        out.append(f'#{r:02X}{g:02X}{b:02X}')
    return out


class r_colour_ramp:
    """``scales::colour_ramp(colors)``: x in [0, 1] -> '#RRGGBB' (None for NA/outside)."""

    def __init__(self, colors):
        colors = [c.lower() if isinstance(c, str) else c for c in colors]
        if len(colors) < 2:
            raise ValueError('a colour ramp needs at least two colours')
        self.colors = tuple(colors)
        self._lab = _rgb_to_lab(_rgb255(colors))
        n = len(colors)                                    # R seq(0, 1, length.out = n)
        self._x = np.array([0.] + [k * (1. / (n - 1)) for k in range(1, n - 1)] + [1.])

    def __call__(self, x):
        x = np.asarray(x, dtype=float).reshape(-1)
        ok = np.isfinite(x) & (x >= 0) & (x <= 1)          # stats::approxfun rule = 1 -> NA outside
        lab = np.full((len(x), 3), np.nan)
        if ok.any():
            lab[ok] = np.stack([_r_approx1(x[ok], self._x, self._lab[:, k]) for k in range(3)], axis=1)
        return _lab_to_hex(lab)


def _r_approx1(v, x, y):
    """stats::approxfun(x, y) linear interpolation with R's approx1 arithmetic:
    y[i] + (y[j] - y[i]) * ((v - x[i]) / (x[j] - x[i])), exact at knots."""
    i = np.clip(np.searchsorted(x, v, side='right') - 1, 0, len(x) - 2)
    j = i + 1
    out = y[i] + (y[j] - y[i]) * ((v - x[i]) / (x[j] - x[i]))
    out = np.where(v == x[i], y[i], out)
    return np.where(v == x[j], y[j], out)


def _r_zero_range(x, tol=1000 * np.finfo(float).eps):
    """scales::zero_range."""
    a, b = float(x[0]), float(x[1])
    if a == b:
        return True
    if np.isinf(a) and np.isinf(b):
        return False
    m = min(abs(a), abs(b))
    return False if m == 0 else abs((a - b) / m) < tol


def r_rescale(x, to=(0, 1), _from=None):
    """scales::rescale.numeric: (x - from[1]) / diff(from) * diff(to) + to[1].

    mizani's rescale interpolates with np.interp, which can differ from R in
    the last bit and flip an 8-bit colour channel.
    """
    x = np.asarray(x, dtype=float)
    if _from is None:
        _from = (np.nanmin(x), np.nanmax(x))
    if _r_zero_range(_from) or _r_zero_range(to):
        return np.where(np.isnan(x), np.nan, (to[0] + to[1]) / 2)
    return (x - _from[0]) / (_from[1] - _from[0]) * (to[1] - to[0]) + to[0]


def scale_color_r_gradientn(colors, **kwargs):
    """plotnine ``scale_color_gradientn`` with R's Lab ``colour_ramp`` palette
    and ``scales::rescale`` arithmetic."""
    from plotnine import scale_color_gradientn
    scale = scale_color_gradientn(colors=list(colors), **kwargs)
    scale.palette = r_colour_ramp(colors)
    scale.rescaler = r_rescale
    return scale


def _r_hcl(hues, c=100., l=65.):
    """farver::encode_colour(cbind(h, c, l), from = "hcl") (polar Luv, D65)."""
    h = np.asarray(hues, dtype=float) * np.pi / 180.
    u, v = np.cos(h) * c, np.sin(h) * c
    eps, kappa = 216. / 24389., 24389. / 27.
    y = ((l + 16.) / 116.) ** 3 if l > eps * kappa else l / kappa
    wx, wy, wz = _WHITE
    tmp = wx + 15. * wy + 3. * wz
    up, vp = 4. * wx / tmp, 9. * wy / tmp
    a_ = (52. * l / (u + 13. * l * up) - 1.) / 3.
    b_ = -5. * y
    c_ = -1. / 3.
    d_ = y * (39. * l / (v + 13. * l * vp) - 5.)
    x = (d_ - b_) / (a_ - c_)
    z = x * a_ + b_
    return _xyz_to_hex(np.stack([x * 100., np.full_like(x, y * 100.), z * 100.], axis=1))


def r_hue_pal(n):
    """``scales::hue_pal()(n)`` (h = 15 + c(0, 360), c = 100, l = 65)."""
    n = int(n)
    if n < 1:
        raise ValueError('hue palette needs at least one colour')
    lo, hi = 15., 375. - 360. / n          # (diff(h) %% 360) < 1 -> h[2] - 360 / n
    if n == 1:
        hues = [lo]
    else:                                   # R seq.default(from, to, length.out = n)
        step = (hi - lo) / (n - 1)
        hues = [lo] + [lo + k * step for k in range(1, n - 1)] + [hi]
    return _r_hcl([h - 360. if h >= 360. else h for h in hues])


def _grdevices_hcl(h, c, l):
    """grDevices::hcl(h, c, l, fixup = TRUE) (colors.c hcl2rgb, D65, gamma 2.4)."""
    wy, wu, wv = 100., 0.1978398, 0.4683363
    out = []
    for hue in np.atleast_1d(np.asarray(h, dtype=float)):
        hr = 0.01745329251994329576 * hue
        u_, v_ = c * np.cos(hr), c * np.sin(hr)
        if l <= 0 and u_ == 0 and v_ == 0:
            x = y = z = 0.
        else:
            y = wy * (((l + 16.) / 116.) ** 3 if l > 7.999592 else l / 903.3)
            u = u_ / (13. * l) + wu
            v = v_ / (13. * l) + wv
            x = 9.0 * y * u / (4. * v)
            z = -x / 3. - 5. * y + 3. * y / v

        def gtrans(t):
            return 1.055 * t ** (1. / 2.4) - 0.055 if t > 0.00304 else 12.92 * t
        rgb = (gtrans((3.240479 * x - 1.537150 * y - 0.498535 * z) / wy),
               gtrans((-0.969256 * x + 1.875992 * y + 0.041556 * z) / wy),
               gtrans((0.055648 * x - 0.204043 * y + 1.057311 * z) / wy))
        ints = [min(max(int(255. * t + .5), 0), 255) for t in rgb]      # C (int) truncation, FixupColor
        out.append('#%02X%02X%02X' % tuple(ints))
    return out


_HCL_QUALITATIVE = {'dark3': (0., 80., 60.)}      # grDevices:::.hcl_colors_parameters: h1, c1, l1


def r_hcl_colors(n, palette='Dark 3'):
    """``grDevices::hcl.colors(n, palette)`` for the qualitative "Dark 3" palette."""
    import re
    key = re.sub(r'[-, _,(). ]', '', str(palette)).lower()
    if key not in _HCL_QUALITATIVE:
        raise ValueError(f'unsupported hcl.colors palette: {palette!r} (only "Dark 3")')
    n = int(n)
    if n < 1:
        return []
    h1, c1, l1 = _HCL_QUALITATIVE[key]
    h2 = h1 + 360. * (n - 1) / n
    i = [1.] if n == 1 else [1. + k * ((0. - 1.) / (n - 1)) for k in range(n - 1)] + [0.]  # seq.int(1, 0, length.out = n)
    return _grdevices_hcl([h2 - (h2 - h1) * t for t in i], c1, l1)


def r_color_ramp_palette(colors, n):
    """``grDevices::colorRampPalette(colors)(n)``: linear RGB approxfun, rgb() 8-bit encoding."""
    n = int(n)
    if n < 1:
        return []
    rgb = _rgb255(colors) / 255.
    k = len(rgb)
    if k < 2:
        raise ValueError('colorRampPalette needs at least two colours here')
    knots = np.array([0.] + [j * (1. / (k - 1)) for j in range(1, k - 1)] + [1.])
    x = np.array([0.] if n == 1 else [0.] + [j * (1. / (n - 1)) for j in range(1, n - 1)] + [1.])
    channels = [np.clip(_r_approx1(x, knots, rgb[:, c]), 0., 1.) * 255. for c in range(3)]
    out = []
    for r, g, b in zip(*channels):
        ints = [int(t) for t in (r, g, b)]          # rgb(maxColorValue = 255) coerces to integer (truncates)
        out.append('#%02X%02X%02X' % tuple(ints))
    return out


# ICU root collation (CLDR "en" == root) primary order of printable ASCII
# non-alphanumerics, measured with stringr::str_sort on characters 32..126.
_ICU_PUNCT = ' _-,;:!?.\'"()[]{}@*/\\&#%`^+<=>|~$'
_PUNCT_RANK = {c: i for i, c in enumerate(_ICU_PUNCT)}


_HAN_RANK = None


def _han_rank():
    global _HAN_RANK
    if _HAN_RANK is None:
        from sctidy._utils.icu_han_order import HAN_ORDER
        _HAN_RANK = {c: i for i, c in enumerate(HAN_ORDER)}
    return _HAN_RANK


def _icu_key(label):
    """(primary, tertiary) sort key; also reports whether a fallback was used.

    Exact (verified against R) for printable ASCII and CJK Unified Ideographs
    U+4E00..U+9FFF / Ext-A U+3400..U+4DBF (ICU radical-stroke order, after all
    ASCII letters). Any other character falls back to codepoint order after
    those weights; R/ICU may order such labels differently.
    """
    if not isinstance(label, str):
        raise ValueError(f'category labels must be strings; got {label!r}')
    han = _han_rank()
    primary, tertiary = [], []
    fallback = False
    i, n = 0, len(label)
    while i < n:
        c = label[i]
        if '0' <= c <= '9':
            j = i
            while j < n and '0' <= label[j] <= '9':
                j += 1
            digits = label[i:j].lstrip('0') or '0'          # ICU numeric: leading zeros ignored
            primary.append((1, len(digits), digits))
            tertiary.append(0)
            i = j
            continue
        if c.isascii() and c.isalpha():
            primary.append((2, 0, c.lower()))
            tertiary.append(1 if c.isupper() else 0)       # lowercase before uppercase
        elif c in _PUNCT_RANK:
            primary.append((0, _PUNCT_RANK[c], ''))
            tertiary.append(0)
        elif c in han:
            primary.append((3, han[c], ''))
            tertiary.append(0)
        else:
            primary.append((4, ord(c), ''))
            tertiary.append(0)
            fallback = True
        i += 1
    return (tuple(primary), tuple(tertiary)), fallback


def icu_numeric_sort(labels):
    """``stringr::str_sort(labels, numeric = TRUE)``; ties keep input order.

    Exact for printable ASCII and CJK Unified Ideographs (URO, Ext-A). Labels
    with other characters (e.g. full-width forms, accented or Greek letters,
    CJK punctuation, other CJK blocks) get a deterministic codepoint fallback
    after the ASCII/CJK weights and one UserWarning: R may order them
    differently.
    """
    labels = list(labels)
    keys = [_icu_key(x) for x in labels]
    odd = [x for x, (_, fb) in zip(labels, keys) if fb]
    if odd:
        import warnings
        warnings.warn('Category order may differ from R stringr::str_sort (ICU) for labels with '
                      'characters outside printable ASCII and CJK Unified Ideographs '
                      f'(codepoint fallback): {", ".join(map(repr, odd[:5]))}'
                      + (' ...' if len(odd) > 5 else ''), UserWarning, stacklevel=2)
    order = sorted(range(len(labels)), key=lambda k: keys[k][0])
    return [labels[k] for k in order]


# grDevices:::.hcl_colors_parameters (R 4.4.3), rows in hcl.pals() order:
# name -> (type, h1, h2, h3, c1, c2, c3, l1, l2, l3, p1, p2, p3, p4, cmax1, cmax2); None = NA.
_HCL_PARAMETERS = {
    'Pastel 1': ('qualitative', 0, None, None, 35, None, None, 85, None, None, None, None, None, None, None, None),
    'Dark 2': ('qualitative', 0, None, None, 50, None, None, 60, None, None, None, None, None, None, None, None),
    'Dark 3': ('qualitative', 0, None, None, 80, None, None, 60, None, None, None, None, None, None, None, None),
    'Set 2': ('qualitative', 0, None, None, 60, None, None, 70, None, None, None, None, None, None, None, None),
    'Set 3': ('qualitative', 10, None, None, 50, None, None, 80, None, None, None, None, None, None, None, None),
    'Warm': ('qualitative', 90, -30, None, 50, None, None, 70, None, None, None, None, None, None, None, None),
    'Cold': ('qualitative', 270, 150, None, 50, None, None, 70, None, None, None, None, None, None, None, None),
    'Harmonic': ('qualitative', 60, 240, None, 50, None, None, 70, None, None, None, None, None, None, None, None),
    'Dynamic': ('qualitative', 30, None, None, 50, None, None, 70, None, None, None, None, None, None, None, None),
    'Grays': ('sequential', 0, None, None, 0, None, None, 10, 98, None, 1.3, None, None, None, None, None),
    'Light Grays': ('sequential', 0, None, None, 0, None, None, 30, 90, None, 1.5, None, None, None, None, None),
    'Blues 2': ('sequential', 260, None, None, 80, None, None, 30, 90, None, 1.5, None, None, None, None, None),
    'Blues 3': ('sequential', 245, None, None, 50, None, None, 20, 98, None, 0.8, 1.4, None, None, 75, None),
    'Purples 2': ('sequential', 270, None, None, 70, None, None, 25, 95, None, 1.2, None, None, None, None, None),
    'Purples 3': ('sequential', 270, None, None, 50, None, None, 20, 98, None, 0.9, 1.4, None, None, 75, None),
    'Reds 2': ('sequential', 10, None, None, 85, None, None, 25, 95, None, 1.3, None, None, None, None, None),
    'Reds 3': ('sequential', 10, None, None, 65, None, None, 20, 97, None, 1.1, 1.3, None, None, 150, None),
    'Greens 2': ('sequential', 135, None, None, 45, None, None, 35, 95, None, 1.3, None, None, None, None, None),
    'Greens 3': ('sequential', 135, None, None, 35, None, None, 25, 98, None, 1, 1.5, None, None, 70, None),
    'Oslo': ('sequential', 250, None, None, 0, 0, None, 99, 1, None, 1, None, None, None, 70, None),
    'Purple-Blue': ('sequential', 300, 200, None, 60, 0, None, 25, 95, None, 0.7, 1.3, None, None, None, None),
    'Red-Purple': ('sequential', 10, -80, None, 80, 5, None, 25, 95, None, 0.7, 1.3, None, None, None, None),
    'Red-Blue': ('sequential', 0, -100, None, 80, 40, None, 40, 75, None, 1, 1, None, None, None, None),
    'Purple-Orange': ('sequential', -83, 20, None, 65, 18, None, 32, 90, None, 0.5, 1, None, None, None, None),
    'Purple-Yellow': ('sequential', 320, 80, None, 60, 20, None, 30, 95, None, 0.7, 1.3, None, None, 65, None),
    'Blue-Yellow': ('sequential', 265, 80, None, 60, 10, None, 25, 95, None, 0.7, 2, None, None, None, None),
    'Green-Yellow': ('sequential', 140, 80, None, 50, 10, None, 40, 97, None, 0.7, 1.8, None, None, None, None),
    'Red-Yellow': ('sequential', 10, 85, None, 80, 10, None, 25, 95, None, 0.4, 1.3, None, None, None, None),
    'Heat': ('sequential', 0, 90, None, 80, 30, None, 30, 90, None, 0.2, 2, None, None, None, None),
    'Heat 2': ('sequential', 0, 90, None, 100, 30, None, 50, 90, None, 0.2, 1, None, None, None, None),
    'Terrain': ('sequential', 130, 0, None, 80, 0, None, 60, 95, None, 0.1, 1, None, None, None, None),
    'Terrain 2': ('sequential', 130, 30, None, 65, 0, None, 45, 90, None, 0.5, 1.5, None, None, None, None),
    'Viridis': ('sequential', 300, 75, None, 40, 95, None, 15, 90, None, 1, 1.1, None, None, None, None),
    'Plasma': ('sequential', -100, 100, None, 60, 100, None, 15, 95, None, 2, 0.9, None, None, None, None),
    'Inferno': ('sequential', -100, 85, None, 0, 65, None, 1, 98, None, 1.1, 0.9, None, None, 120, None),
    'Rocket': ('sequential', -70, 60, None, 0, 10, None, 2, 97, None, 0.8, 0.8, None, None, 130, None),
    'Mako': ('sequential', 325, 130, None, 0, 18, None, 2, 95, None, 1, 1, None, None, 70, None),
    'Dark Mint': ('sequential', 240, 130, None, 30, 33, None, 25, 95, None, 1, None, None, None, None, None),
    'Mint': ('sequential', 205, 140, None, 40, 12, None, 34, 94, None, 0.5, 1, None, None, None, None),
    'BluGrn': ('sequential', 215, 120, None, 25, 30, None, 31, 88, None, 0.7, 1.1, None, None, 45, None),
    'Teal': ('sequential', 240, 180, None, 35, 15, None, 35, 92, None, 0.6, 1.1, None, None, 40, None),
    'TealGrn': ('sequential', 220, 125, None, 44, 50, None, 49, 90, None, 0.8, 1.2, None, None, 60, None),
    'Emrld': ('sequential', 224, 105, None, 23, 55, None, 25, 92, None, 1.5, 1, None, None, None, None),
    'BluYl': ('sequential', 250, 90, None, 40, 55, None, 33, 98, None, 0.5, 1, None, None, None, None),
    'ag_GrnYl': ('sequential', 225, 87, None, 27, 86, None, 34, 92, None, 0.9, None, None, None, None, None),
    'Peach': ('sequential', 15, 50, None, 128, 30, None, 55, 90, None, 1.1, None, None, None, None, None),
    'PinkYl': ('sequential', -4, 80, None, 100, 47, None, 55, 96, None, 1, None, None, None, None, None),
    'Burg': ('sequential', -10, 10, None, 40, 40, None, 25, 85, None, 1.2, 1, None, None, 75, None),
    'BurgYl': ('sequential', -10, 55, None, 45, 30, None, 30, 90, None, 0.7, 1, None, None, 80, None),
    'RedOr': ('sequential', -3, 53, None, 75, 42, None, 44, 86, None, 0.8, 1, None, None, 90, None),
    'OrYel': ('sequential', 5, 72, None, 120, 49, None, 56, 87, None, 1, None, None, None, 125, None),
    'Purp': ('sequential', 270, 300, None, 55, 20, None, 42, 92, None, 0.6, 1, None, None, 60, None),
    'PurpOr': ('sequential', -83, 20, None, 55, 18, None, 32, 90, None, 0.6, 1, None, None, 65, None),
    'Sunset': ('sequential', -80, 78, None, 60, 55, None, 40, 91, None, 0.8, 1, None, None, 75, None),
    'Magenta': ('sequential', 312, 358, None, 50, 24, None, 27, 85, None, 0.6, 1.1, None, None, 65, None),
    'SunsetDark': ('sequential', -35, 50, None, 55, 60, None, 30, 90, None, 1.2, 1, None, None, 120, None),
    'ag_Sunset': ('sequential', -85, 70, None, 70, 45, None, 25, 85, None, 0.6, 1, None, None, 105, None),
    'BrwnYl': ('sequential', -20, 70, None, 30, 20, None, 20, 90, None, 1, 1.1, None, None, 60, None),
    'YlOrRd': ('sequential', 5, 85, None, 75, 40, None, 25, 99, None, 1.6, 1.3, None, None, 180, None),
    'YlOrBr': ('sequential', 20, 85, None, 50, 20, None, 25, 99, None, 1.3, 1.5, None, None, 150, None),
    'OrRd': ('sequential', 0, 60, None, 90, 10, None, 25, 97, None, 1, 1.5, None, None, 135, None),
    'Oranges': ('sequential', 20, 55, None, 70, 10, None, 30, 97, None, 1.2, 1.3, None, None, 150, None),
    'YlGn': ('sequential', 160, 85, None, 25, 20, None, 25, 99, None, 1.2, 1.6, None, None, 70, None),
    'YlGnBu': ('sequential', 270, 90, None, 40, 25, None, 15, 99, None, 2, 1.5, None, None, 90, None),
    'Reds': ('sequential', 0, 35, None, 65, 5, None, 20, 97, None, 1.1, 1.3, None, None, 150, None),
    'RdPu': ('sequential', -70, 40, None, 45, 5, None, 15, 97, None, 1, 1.3, None, None, 100, None),
    'PuRd': ('sequential', 20, -95, None, 60, 5, None, 20, 97, None, 1.6, 1.1, None, None, 140, None),
    'Purples': ('sequential', 275, 270, None, 55, 5, None, 20, 99, None, 1.3, 1.3, None, None, 70, None),
    'PuBuGn': ('sequential', 160, 320, None, 25, 5, None, 25, 98, None, 1.4, 1.2, None, None, 70, None),
    'PuBu': ('sequential', 240, 260, None, 30, 5, None, 25, 98, None, 1.5, 1.2, None, None, 70, None),
    'Greens': ('sequential', 135, 115, None, 35, 5, None, 25, 98, None, 1, 1.5, None, None, 70, None),
    'BuGn': ('sequential', 125, 200, None, 30, 5, None, 25, 98, None, 1.4, 1.6, None, None, 65, None),
    'GnBu': ('sequential', 265, 95, None, 55, 10, None, 25, 97, None, 1.3, 1.7, None, None, 80, None),
    'BuPu': ('sequential', 320, 200, None, 40, 5, None, 15, 98, None, 1.2, 1.3, None, None, 65, None),
    'Blues': ('sequential', 260, 220, None, 45, 5, None, 25, 98, None, 1.2, 1.3, None, None, 70, None),
    'Lajolla': ('sequential', 90, -20, None, 40, 5, None, 99, 5, None, 0.7, 0.8, None, None, 100, None),
    'Turku': ('sequential', 10, 120, None, 20, 0, None, 95, 1, None, 1.7, 0.8, None, None, 55, None),
    'Hawaii': ('sequential', -30, 200, None, 70, 35, None, 30, 92, None, 0.3, 1, None, None, 75, None),
    'Batlow': ('sequential', 270, -40, None, 35, 35, None, 12, 88, None, 0.6, 1.1, None, None, 75, None),
    'Blue-Red': ('diverging', 260, 0, None, 80, None, None, 30, 90, None, 1.5, None, None, None, None, None),
    'Blue-Red 2': ('diverging', 260, 0, None, 100, None, None, 50, 90, None, 1, None, None, None, None, None),
    'Blue-Red 3': ('diverging', 255, 12, None, 50, None, None, 20, 97, None, 1, 1.3, None, None, 80, None),
    'Red-Green': ('diverging', 340, 128, None, 60, None, None, 30, 97, None, 0.8, 1.5, None, None, 80, None),
    'Purple-Green': ('diverging', 300, 128, None, 30, None, None, 20, 95, None, 1, 1.4, None, None, 65, None),
    'Purple-Brown': ('diverging', 270, 40, None, 30, None, None, 20, 98, None, 0.8, 1.2, None, None, 70, None),
    'Green-Brown': ('diverging', 180, 55, None, 40, None, None, 25, 97, None, 0.8, 1.4, None, None, 65, None),
    'Blue-Yellow 2': ('diverging', 265, 80, None, 80, None, None, 40, 95, None, 1.2, None, None, None, None, None),
    'Blue-Yellow 3': ('diverging', 265, 80, None, 80, None, None, 70, 95, None, 0.5, 2, None, None, None, None),
    'Green-Orange': ('diverging', 130, 43, None, 100, None, None, 70, 90, None, 1, None, None, None, None, None),
    'Cyan-Magenta': ('diverging', 180, 330, None, 59, None, None, 75, 95, None, 1.5, None, None, None, None, None),
    'Tropic': ('diverging', 195, 325, None, 70, None, None, 55, 95, None, 1, None, None, None, None, None),
    'Broc': ('diverging', 240, 85, None, 30, None, None, 15, 98, None, 0.9, None, None, None, 45, None),
    'Cork': ('diverging', 245, 125, None, 30, None, None, 15, 95, None, 0.9, 1.1, None, None, 55, None),
    'Vik': ('diverging', 240, 55, None, 45, None, None, 15, 95, None, 0.8, 1.1, None, None, 65, None),
    'Berlin': ('diverging', 240, 15, None, 60, None, None, 75, 5, None, 1.2, 1.5, None, None, 80, None),
    'Lisbon': ('diverging', 240, 85, None, 30, None, None, 98, 8, None, 1, None, None, None, 45, None),
    'Tofino': ('diverging', 260, 120, None, 45, None, None, 90, 5, None, 0.8, 1, None, None, 55, None),
    'ArmyRose': ('divergingx', 0, None, 93, 73, 18, 47, 58, 98, 52, 1.5, 0.8, 0.8, 1, None, 55),
    'Earth': ('divergingx', 43, 82, 221, 61, 30, 45, 50, 92, 52, 1, 1, 0.8, 1, None, 10),
    'Fall': ('divergingx', 133, 77, 21, 20, 35, 100, 35, 95, 50, 1, None, 1.5, None, None, None),
    'Geyser': ('divergingx', 192, 77, 21, 40, 35, 100, 50, 95, 50, 1, 1, 1.2, 1, 20, None),
    'TealRose': ('divergingx', 190, 77, 0, 50, 25, 80, 55, 92, 55, 1.5, 1, 1.8, 1, 15, None),
    'Temps': ('divergingx', 191, 80, -4, 43, 50, 78, 55, 89, 54, 1.6, 1, 1, 1, 57, 85),
    'PuOr': ('divergingx', 40, None, 270, 70, 0, 30, 30, 98, 10, 0.6, 1.4, 1.5, 1.3, 100, 65),
    'RdBu': ('divergingx', 20, None, 230, 60, 0, 50, 20, 98, 15, 1.4, 1.2, 1.5, 1.5, 125, 90),
    'RdGy': ('divergingx', 5, 50, 50, 60, 0, 0, 20, 98, 20, 1.2, 1.2, 1, 1.2, 125, None),
    'PiYG': ('divergingx', 340, None, 115, 75, 0, 50, 30, 98, 35, 1.3, 1.4, 0.8, 1.5, 100, 80),
    'PRGn': ('divergingx', 300, None, 128, 30, 0, 30, 15, 97, 25, 1.3, 1.2, 0.9, 1.5, 65, 65),
    'BrBG': ('divergingx', 55, None, 180, 40, 0, 30, 25, 97, 20, 0.8, 1.4, 0.8, 1.4, 75, 45),
    'RdYlBu': ('divergingx', 10, 85, 260, 105, 45, 70, 35, 98, 35, 1.5, 1.2, 0.6, 1.2, 150, 10),
    'RdYlGn': ('divergingx', 10, 85, 140, 105, 45, 50, 35, 98, 35, 1.5, 1.2, 0.8, 1.2, 150, 75),
    'Spectral': ('divergingx', 0, 85, 270, 90, 45, 65, 37, 98, 37, 1, 1.2, 1, 1.2, 120, None),
    'Zissou 1': ('divergingx', 218, 71, 12, 46, 88, 165, 59, 82, 52, 0.2, 1, 3, 1, 33, None),
    'Cividis': ('divergingx', 255, None, 75, 30, 0, 95, 13, 52, 92, 1.1, 1, 1, None, 47, None),
    'Roma': ('divergingx', 10, 120, 265, 80, 25, 80, 25, 92, 25, 0.4, 1.5, 1, 1.2, None, None),
}
R_HCL_PALS = tuple(_HCL_PARAMETERS)          # grDevices::hcl.pals()


def _hcl_fx(name):
    """grDevices::hcl.colors name normalisation: drop - , _ \\ ( ) space . and lower-case."""
    import re
    return re.sub(r'[-, _\\(). ]', '', str(name)).lower()


def _hcl_charmatch(palette):
    """``charmatch(fx(palette), fx(rownames(.hcl_colors_parameters)))`` -> name.

    Exact (normalised) matches win; otherwise a unique prefix match. Raises the
    R errors for no match / ambiguity.
    """
    key = _hcl_fx(palette)
    names = list(_HCL_PARAMETERS)
    keys = [_hcl_fx(x) for x in names]
    exact = [i for i, k in enumerate(keys) if k == key]
    hits = exact or [i for i, k in enumerate(keys) if k.startswith(key)]
    if not hits:
        raise ValueError("'palette' does not match any given palette")
    if len(hits) > 1:
        raise ValueError("'palette' is ambiguous")
    return names[hits[0]]


def _grdevices_hcl_each(h, c, l):
    """Vectorised ``grDevices::hcl(h, c, l, fixup = TRUE)`` (recycled to a common length)."""
    h, c, l = np.broadcast_arrays(np.asarray(h, dtype=float), np.asarray(c, dtype=float),
                                  np.asarray(l, dtype=float))
    out = []
    for hi, ci, li in zip(h.ravel(), c.ravel(), l.ravel()):
        if li < 0 or li > 100 or ci < 0:
            raise ValueError('invalid hcl color')
        out.append(_grdevices_hcl([hi], ci, li)[0])
    return out


def r_hcl_pal_colors(n, palette='viridis', rev=False):
    """``grDevices::hcl.colors(n, palette, rev = rev)`` for every ``hcl.pals()`` palette.

    Ports the qualitative / sequential / diverging / divergingx trajectories of
    R 4.4 grDevices with the parameter table above and grDevices' own polar
    Luv conversion (``fixup = TRUE``). Checked against R for all palettes by
    tests/regulon/test_pyscenic_plots_r_oracle.py.
    """
    n = int(n)
    if n < 1:
        return []
    name = _hcl_charmatch(palette)
    typ, h1, h2, h3, c1, c2, c3, l1, l2, l3, p1, p2, p3, p4, cmax1, cmax2 = (
        _HCL_PARAMETERS[name][0], *[np.nan if v is None else float(v) for v in _HCL_PARAMETERS[name][1:]])

    def lintrj(i, a, b):
        return b - (b - a) * i

    def tritrj(i, j, a, b, m):
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(i <= j, b - (b - m) * i / j, m - (m - a) * np.abs((i - j) / (1 - j)))

    def seqhcl(i, h1, h2, c1, c2, l1, l2, p1, p2, cmax):
        i = np.asarray(i, dtype=float)
        with np.errstate(divide='ignore', invalid='ignore'):
            j = 1. / (1. + np.abs(cmax - c1) / np.abs(cmax - c2))
        if not np.isnan(j) and (j <= 0 or 1 <= j):
            j = np.nan
        chroma = lintrj(i ** p1, c1, c2) if np.isnan(j) else tritrj(i ** p1, j, c1, c2, cmax)
        return _grdevices_hcl_each(lintrj(i, h1, h2), chroma, lintrj(i ** p2, l1, l2))

    def seq_1_0(n):                      # seq.int(1, 0, length.out = n)
        if n == 1:
            return np.array([1.])
        by = (0. - 1.) / (n - 1)
        return np.array([1.] + [1. + k * by for k in range(1, n - 1)] + [0.])

    if typ == 'qualitative':
        if np.isnan(h2):
            h2 = h1 + 360. * (n - 1) / n
        i = seq_1_0(n)
        col = _grdevices_hcl_each(lintrj(i, h1, h2), c1, l1)
    elif typ == 'sequential':
        h2 = h1 if np.isnan(h2) else h2
        c2 = 0. if np.isnan(c2) else c2
        p2 = p1 if np.isnan(p2) else p2
        col = seqhcl(seq_1_0(n), h1, h2, c1, c2, l1, l2, p1, p2, cmax1)
    else:
        p2 = p1 if np.isnan(p2) else p2
        n2 = int(np.ceil(n / 2))
        by = -2. / (n - 1) if n > 1 else 0.
        i = np.array([0.]) if n == 1 else np.array([1. + k * by for k in range(n2)])
        if typ == 'diverging':
            col = (seqhcl(i, h1, h1, c1, 0., l1, l2, p1, p2, cmax1)
                   + seqhcl(i, h2, h2, c1, 0., l1, l2, p1, p2, cmax1)[::-1])
        else:                                                    # divergingx
            p4 = p2 if np.isnan(p4) else p4
            col = (seqhcl(i, h1, h1 if np.isnan(h2) else h2, c1, c2, l1, l2, p1, p2, cmax1)
                   + seqhcl(i, h3, h3 if np.isnan(h2) else h2, c3, c2, l3, l2, p3, p4, cmax2)[::-1])
        if n // 2 < n2:
            del col[n2 - 1]
    return col[::-1] if rev else col


def r_gradient_n_pal(colors, values=None):
    """``scales::pal_gradient_n(colours, values)``: optional ``approxfun(values,
    seq(0, 1, length.out = length(values)))`` remap, then the Lab ``colour_ramp``."""
    ramp = r_colour_ramp(colors)
    if values is None:
        return ramp
    knots = np.asarray(values, dtype=float)
    if len(knots) < 2 or not np.isfinite(knots).all() or (np.diff(knots) <= 0).any():
        raise ValueError('values must be at least two increasing finite numbers')
    m = len(knots)
    xs = np.array([0.] + [k * (1. / (m - 1)) for k in range(1, m - 1)] + [1.])

    def palette(x):
        x = np.asarray(x, dtype=float).reshape(-1)
        ok = np.isfinite(x) & (x >= knots[0]) & (x <= knots[-1])     # approxfun rule = 1 -> NA
        y = np.full(len(x), np.nan)
        if ok.any():
            y[ok] = _r_approx1(x[ok], knots, xs)
        return ramp(y)
    return palette


def scale_fill_r_gradientn(colors, values=None, **kwargs):
    """plotnine ``scale_fill_gradientn`` with ggplot2's ``pal_gradient_n`` (Lab
    ``colour_ramp``, optional ``values`` remap) and ``scales::rescale``."""
    from plotnine import scale_fill_gradientn
    scale = scale_fill_gradientn(colors=list(colors), **kwargs)
    scale.palette = r_gradient_n_pal(colors, values)
    scale.rescaler = r_rescale
    return scale

# grDevices::colors() (R 4.4.3) -> col2rgb() as #RRGGBB, in colors() order.
_R_COLOUR_TABLE = '''
white=FFFFFF aliceblue=F0F8FF antiquewhite=FAEBD7 antiquewhite1=FFEFDB antiquewhite2=EEDFCC
antiquewhite3=CDC0B0 antiquewhite4=8B8378 aquamarine=7FFFD4 aquamarine1=7FFFD4 aquamarine2=76EEC6
aquamarine3=66CDAA aquamarine4=458B74 azure=F0FFFF azure1=F0FFFF azure2=E0EEEE azure3=C1CDCD
azure4=838B8B beige=F5F5DC bisque=FFE4C4 bisque1=FFE4C4 bisque2=EED5B7 bisque3=CDB79E bisque4=8B7D6B
black=000000 blanchedalmond=FFEBCD blue=0000FF blue1=0000FF blue2=0000EE blue3=0000CD blue4=00008B
blueviolet=8A2BE2 brown=A52A2A brown1=FF4040 brown2=EE3B3B brown3=CD3333 brown4=8B2323
burlywood=DEB887 burlywood1=FFD39B burlywood2=EEC591 burlywood3=CDAA7D burlywood4=8B7355
cadetblue=5F9EA0 cadetblue1=98F5FF cadetblue2=8EE5EE cadetblue3=7AC5CD cadetblue4=53868B
chartreuse=7FFF00 chartreuse1=7FFF00 chartreuse2=76EE00 chartreuse3=66CD00 chartreuse4=458B00
chocolate=D2691E chocolate1=FF7F24 chocolate2=EE7621 chocolate3=CD661D chocolate4=8B4513
coral=FF7F50 coral1=FF7256 coral2=EE6A50 coral3=CD5B45 coral4=8B3E2F cornflowerblue=6495ED
cornsilk=FFF8DC cornsilk1=FFF8DC cornsilk2=EEE8CD cornsilk3=CDC8B1 cornsilk4=8B8878 cyan=00FFFF
cyan1=00FFFF cyan2=00EEEE cyan3=00CDCD cyan4=008B8B darkblue=00008B darkcyan=008B8B
darkgoldenrod=B8860B darkgoldenrod1=FFB90F darkgoldenrod2=EEAD0E darkgoldenrod3=CD950C
darkgoldenrod4=8B6508 darkgray=A9A9A9 darkgreen=006400 darkgrey=A9A9A9 darkkhaki=BDB76B
darkmagenta=8B008B darkolivegreen=556B2F darkolivegreen1=CAFF70 darkolivegreen2=BCEE68
darkolivegreen3=A2CD5A darkolivegreen4=6E8B3D darkorange=FF8C00 darkorange1=FF7F00
darkorange2=EE7600 darkorange3=CD6600 darkorange4=8B4500 darkorchid=9932CC darkorchid1=BF3EFF
darkorchid2=B23AEE darkorchid3=9A32CD darkorchid4=68228B darkred=8B0000 darksalmon=E9967A
darkseagreen=8FBC8F darkseagreen1=C1FFC1 darkseagreen2=B4EEB4 darkseagreen3=9BCD9B
darkseagreen4=698B69 darkslateblue=483D8B darkslategray=2F4F4F darkslategray1=97FFFF
darkslategray2=8DEEEE darkslategray3=79CDCD darkslategray4=528B8B darkslategrey=2F4F4F
darkturquoise=00CED1 darkviolet=9400D3 deeppink=FF1493 deeppink1=FF1493 deeppink2=EE1289
deeppink3=CD1076 deeppink4=8B0A50 deepskyblue=00BFFF deepskyblue1=00BFFF deepskyblue2=00B2EE
deepskyblue3=009ACD deepskyblue4=00688B dimgray=696969 dimgrey=696969 dodgerblue=1E90FF
dodgerblue1=1E90FF dodgerblue2=1C86EE dodgerblue3=1874CD dodgerblue4=104E8B firebrick=B22222
firebrick1=FF3030 firebrick2=EE2C2C firebrick3=CD2626 firebrick4=8B1A1A floralwhite=FFFAF0
forestgreen=228B22 gainsboro=DCDCDC ghostwhite=F8F8FF gold=FFD700 gold1=FFD700 gold2=EEC900
gold3=CDAD00 gold4=8B7500 goldenrod=DAA520 goldenrod1=FFC125 goldenrod2=EEB422 goldenrod3=CD9B1D
goldenrod4=8B6914 gray=BEBEBE gray0=000000 gray1=030303 gray2=050505 gray3=080808 gray4=0A0A0A
gray5=0D0D0D gray6=0F0F0F gray7=121212 gray8=141414 gray9=171717 gray10=1A1A1A gray11=1C1C1C
gray12=1F1F1F gray13=212121 gray14=242424 gray15=262626 gray16=292929 gray17=2B2B2B gray18=2E2E2E
gray19=303030 gray20=333333 gray21=363636 gray22=383838 gray23=3B3B3B gray24=3D3D3D gray25=404040
gray26=424242 gray27=454545 gray28=474747 gray29=4A4A4A gray30=4D4D4D gray31=4F4F4F gray32=525252
gray33=545454 gray34=575757 gray35=595959 gray36=5C5C5C gray37=5E5E5E gray38=616161 gray39=636363
gray40=666666 gray41=696969 gray42=6B6B6B gray43=6E6E6E gray44=707070 gray45=737373 gray46=757575
gray47=787878 gray48=7A7A7A gray49=7D7D7D gray50=7F7F7F gray51=828282 gray52=858585 gray53=878787
gray54=8A8A8A gray55=8C8C8C gray56=8F8F8F gray57=919191 gray58=949494 gray59=969696 gray60=999999
gray61=9C9C9C gray62=9E9E9E gray63=A1A1A1 gray64=A3A3A3 gray65=A6A6A6 gray66=A8A8A8 gray67=ABABAB
gray68=ADADAD gray69=B0B0B0 gray70=B3B3B3 gray71=B5B5B5 gray72=B8B8B8 gray73=BABABA gray74=BDBDBD
gray75=BFBFBF gray76=C2C2C2 gray77=C4C4C4 gray78=C7C7C7 gray79=C9C9C9 gray80=CCCCCC gray81=CFCFCF
gray82=D1D1D1 gray83=D4D4D4 gray84=D6D6D6 gray85=D9D9D9 gray86=DBDBDB gray87=DEDEDE gray88=E0E0E0
gray89=E3E3E3 gray90=E5E5E5 gray91=E8E8E8 gray92=EBEBEB gray93=EDEDED gray94=F0F0F0 gray95=F2F2F2
gray96=F5F5F5 gray97=F7F7F7 gray98=FAFAFA gray99=FCFCFC gray100=FFFFFF green=00FF00 green1=00FF00
green2=00EE00 green3=00CD00 green4=008B00 greenyellow=ADFF2F grey=BEBEBE grey0=000000 grey1=030303
grey2=050505 grey3=080808 grey4=0A0A0A grey5=0D0D0D grey6=0F0F0F grey7=121212 grey8=141414
grey9=171717 grey10=1A1A1A grey11=1C1C1C grey12=1F1F1F grey13=212121 grey14=242424 grey15=262626
grey16=292929 grey17=2B2B2B grey18=2E2E2E grey19=303030 grey20=333333 grey21=363636 grey22=383838
grey23=3B3B3B grey24=3D3D3D grey25=404040 grey26=424242 grey27=454545 grey28=474747 grey29=4A4A4A
grey30=4D4D4D grey31=4F4F4F grey32=525252 grey33=545454 grey34=575757 grey35=595959 grey36=5C5C5C
grey37=5E5E5E grey38=616161 grey39=636363 grey40=666666 grey41=696969 grey42=6B6B6B grey43=6E6E6E
grey44=707070 grey45=737373 grey46=757575 grey47=787878 grey48=7A7A7A grey49=7D7D7D grey50=7F7F7F
grey51=828282 grey52=858585 grey53=878787 grey54=8A8A8A grey55=8C8C8C grey56=8F8F8F grey57=919191
grey58=949494 grey59=969696 grey60=999999 grey61=9C9C9C grey62=9E9E9E grey63=A1A1A1 grey64=A3A3A3
grey65=A6A6A6 grey66=A8A8A8 grey67=ABABAB grey68=ADADAD grey69=B0B0B0 grey70=B3B3B3 grey71=B5B5B5
grey72=B8B8B8 grey73=BABABA grey74=BDBDBD grey75=BFBFBF grey76=C2C2C2 grey77=C4C4C4 grey78=C7C7C7
grey79=C9C9C9 grey80=CCCCCC grey81=CFCFCF grey82=D1D1D1 grey83=D4D4D4 grey84=D6D6D6 grey85=D9D9D9
grey86=DBDBDB grey87=DEDEDE grey88=E0E0E0 grey89=E3E3E3 grey90=E5E5E5 grey91=E8E8E8 grey92=EBEBEB
grey93=EDEDED grey94=F0F0F0 grey95=F2F2F2 grey96=F5F5F5 grey97=F7F7F7 grey98=FAFAFA grey99=FCFCFC
grey100=FFFFFF honeydew=F0FFF0 honeydew1=F0FFF0 honeydew2=E0EEE0 honeydew3=C1CDC1 honeydew4=838B83
hotpink=FF69B4 hotpink1=FF6EB4 hotpink2=EE6AA7 hotpink3=CD6090 hotpink4=8B3A62 indianred=CD5C5C
indianred1=FF6A6A indianred2=EE6363 indianred3=CD5555 indianred4=8B3A3A ivory=FFFFF0 ivory1=FFFFF0
ivory2=EEEEE0 ivory3=CDCDC1 ivory4=8B8B83 khaki=F0E68C khaki1=FFF68F khaki2=EEE685 khaki3=CDC673
khaki4=8B864E lavender=E6E6FA lavenderblush=FFF0F5 lavenderblush1=FFF0F5 lavenderblush2=EEE0E5
lavenderblush3=CDC1C5 lavenderblush4=8B8386 lawngreen=7CFC00 lemonchiffon=FFFACD
lemonchiffon1=FFFACD lemonchiffon2=EEE9BF lemonchiffon3=CDC9A5 lemonchiffon4=8B8970 lightblue=ADD8E6
lightblue1=BFEFFF lightblue2=B2DFEE lightblue3=9AC0CD lightblue4=68838B lightcoral=F08080
lightcyan=E0FFFF lightcyan1=E0FFFF lightcyan2=D1EEEE lightcyan3=B4CDCD lightcyan4=7A8B8B
lightgoldenrod=EEDD82 lightgoldenrod1=FFEC8B lightgoldenrod2=EEDC82 lightgoldenrod3=CDBE70
lightgoldenrod4=8B814C lightgoldenrodyellow=FAFAD2 lightgray=D3D3D3 lightgreen=90EE90
lightgrey=D3D3D3 lightpink=FFB6C1 lightpink1=FFAEB9 lightpink2=EEA2AD lightpink3=CD8C95
lightpink4=8B5F65 lightsalmon=FFA07A lightsalmon1=FFA07A lightsalmon2=EE9572 lightsalmon3=CD8162
lightsalmon4=8B5742 lightseagreen=20B2AA lightskyblue=87CEFA lightskyblue1=B0E2FF
lightskyblue2=A4D3EE lightskyblue3=8DB6CD lightskyblue4=607B8B lightslateblue=8470FF
lightslategray=778899 lightslategrey=778899 lightsteelblue=B0C4DE lightsteelblue1=CAE1FF
lightsteelblue2=BCD2EE lightsteelblue3=A2B5CD lightsteelblue4=6E7B8B lightyellow=FFFFE0
lightyellow1=FFFFE0 lightyellow2=EEEED1 lightyellow3=CDCDB4 lightyellow4=8B8B7A limegreen=32CD32
linen=FAF0E6 magenta=FF00FF magenta1=FF00FF magenta2=EE00EE magenta3=CD00CD magenta4=8B008B
maroon=B03060 maroon1=FF34B3 maroon2=EE30A7 maroon3=CD2990 maroon4=8B1C62 mediumaquamarine=66CDAA
mediumblue=0000CD mediumorchid=BA55D3 mediumorchid1=E066FF mediumorchid2=D15FEE mediumorchid3=B452CD
mediumorchid4=7A378B mediumpurple=9370DB mediumpurple1=AB82FF mediumpurple2=9F79EE
mediumpurple3=8968CD mediumpurple4=5D478B mediumseagreen=3CB371 mediumslateblue=7B68EE
mediumspringgreen=00FA9A mediumturquoise=48D1CC mediumvioletred=C71585 midnightblue=191970
mintcream=F5FFFA mistyrose=FFE4E1 mistyrose1=FFE4E1 mistyrose2=EED5D2 mistyrose3=CDB7B5
mistyrose4=8B7D7B moccasin=FFE4B5 navajowhite=FFDEAD navajowhite1=FFDEAD navajowhite2=EECFA1
navajowhite3=CDB38B navajowhite4=8B795E navy=000080 navyblue=000080 oldlace=FDF5E6 olivedrab=6B8E23
olivedrab1=C0FF3E olivedrab2=B3EE3A olivedrab3=9ACD32 olivedrab4=698B22 orange=FFA500 orange1=FFA500
orange2=EE9A00 orange3=CD8500 orange4=8B5A00 orangered=FF4500 orangered1=FF4500 orangered2=EE4000
orangered3=CD3700 orangered4=8B2500 orchid=DA70D6 orchid1=FF83FA orchid2=EE7AE9 orchid3=CD69C9
orchid4=8B4789 palegoldenrod=EEE8AA palegreen=98FB98 palegreen1=9AFF9A palegreen2=90EE90
palegreen3=7CCD7C palegreen4=548B54 paleturquoise=AFEEEE paleturquoise1=BBFFFF paleturquoise2=AEEEEE
paleturquoise3=96CDCD paleturquoise4=668B8B palevioletred=DB7093 palevioletred1=FF82AB
palevioletred2=EE799F palevioletred3=CD6889 palevioletred4=8B475D papayawhip=FFEFD5 peachpuff=FFDAB9
peachpuff1=FFDAB9 peachpuff2=EECBAD peachpuff3=CDAF95 peachpuff4=8B7765 peru=CD853F pink=FFC0CB
pink1=FFB5C5 pink2=EEA9B8 pink3=CD919E pink4=8B636C plum=DDA0DD plum1=FFBBFF plum2=EEAEEE
plum3=CD96CD plum4=8B668B powderblue=B0E0E6 purple=A020F0 purple1=9B30FF purple2=912CEE
purple3=7D26CD purple4=551A8B red=FF0000 red1=FF0000 red2=EE0000 red3=CD0000 red4=8B0000
rosybrown=BC8F8F rosybrown1=FFC1C1 rosybrown2=EEB4B4 rosybrown3=CD9B9B rosybrown4=8B6969
royalblue=4169E1 royalblue1=4876FF royalblue2=436EEE royalblue3=3A5FCD royalblue4=27408B
saddlebrown=8B4513 salmon=FA8072 salmon1=FF8C69 salmon2=EE8262 salmon3=CD7054 salmon4=8B4C39
sandybrown=F4A460 seagreen=2E8B57 seagreen1=54FF9F seagreen2=4EEE94 seagreen3=43CD80
seagreen4=2E8B57 seashell=FFF5EE seashell1=FFF5EE seashell2=EEE5DE seashell3=CDC5BF seashell4=8B8682
sienna=A0522D sienna1=FF8247 sienna2=EE7942 sienna3=CD6839 sienna4=8B4726 skyblue=87CEEB
skyblue1=87CEFF skyblue2=7EC0EE skyblue3=6CA6CD skyblue4=4A708B slateblue=6A5ACD slateblue1=836FFF
slateblue2=7A67EE slateblue3=6959CD slateblue4=473C8B slategray=708090 slategray1=C6E2FF
slategray2=B9D3EE slategray3=9FB6CD slategray4=6C7B8B slategrey=708090 snow=FFFAFA snow1=FFFAFA
snow2=EEE9E9 snow3=CDC9C9 snow4=8B8989 springgreen=00FF7F springgreen1=00FF7F springgreen2=00EE76
springgreen3=00CD66 springgreen4=008B45 steelblue=4682B4 steelblue1=63B8FF steelblue2=5CACEE
steelblue3=4F94CD steelblue4=36648B tan=D2B48C tan1=FFA54F tan2=EE9A49 tan3=CD853F tan4=8B5A2B
thistle=D8BFD8 thistle1=FFE1FF thistle2=EED2EE thistle3=CDB5CD thistle4=8B7B8B tomato=FF6347
tomato1=FF6347 tomato2=EE5C42 tomato3=CD4F39 tomato4=8B3626 turquoise=40E0D0 turquoise1=00F5FF
turquoise2=00E5EE turquoise3=00C5CD turquoise4=00868B violet=EE82EE violetred=D02090
violetred1=FF3E96 violetred2=EE3A8C violetred3=CD3278 violetred4=8B2252 wheat=F5DEB3 wheat1=FFE7BA
wheat2=EED8AE wheat3=CDBA96 wheat4=8B7E66 whitesmoke=F5F5F5 yellow=FFFF00 yellow1=FFFF00
yellow2=EEEE00 yellow3=CDCD00 yellow4=8B8B00 yellowgreen=9ACD32
'''
R_COLOURS_HEX = {k: '#' + v for k, v in (item.split('=') for item in _R_COLOUR_TABLE.split())}
assert len(R_COLOURS_HEX) == 657


def r_col2hex(value):
    """``grDevices::col2rgb`` for one colour string -> '#RRGGBB' or '#RRGGBBAA'.

    Accepts R colour names (case- and blank-insensitive, as R's StrMatch) and
    #RGB/#RGBA/#RRGGBB/#RRGGBBAA hex. R palette indices ("1", "2", ...) and
    non-strings are rejected. Raises ValueError with R's message otherwise.
    """
    if not isinstance(value, str):
        raise ValueError(f'invalid color name {value!r}')
    if value.startswith('#'):
        digits = value[1:]
        if len(digits) in (3, 4, 6, 8) and all(c in '0123456789abcdefABCDEF' for c in digits):
            if len(digits) in (3, 4):
                digits = ''.join(c * 2 for c in digits)
            digits = digits.upper()
            return '#' + (digits[:6] if digits[6:] in ('', 'FF') else digits)
        raise ValueError(f"invalid RGB specification '{value}'" if len(digits) not in (3, 4, 6, 8)
                         else f"invalid hex digit in 'color' or 'lty'")
    key = ''.join(value.split()).lower()
    if key == 'transparent':
        return '#FFFFFF00'
    if key in R_COLOURS_HEX:
        return R_COLOURS_HEX[key]
    raise ValueError(f"invalid color name '{value}'")


# ---------------------------------------------------------------------------
# Additions for the plot_preranked_gsea_gene / plot_monocle2_gene_trends ports
# (checked by tests/test_gsea_gene_trends_r_oracle.py).

# RColorBrewer::brewer.pal(5, "Blues") / brewer.pal(5, "Reds") (enrichplot gseaplot2 rank band).
R_BREWER_BLUES_5 = ('#EFF3FF', '#BDD7E7', '#6BAED6', '#3182BD', '#08519C')
R_BREWER_REDS_5 = ('#FEE5D9', '#FCAE91', '#FB6A4A', '#DE2D26', '#A50F15')


def r_seq_length_out(start, stop, n):
    """``seq(from, to, length.out = n)`` for doubles (R seq.default arithmetic:
    ``c(from, from + seq_len(n - 2) * ((to - from) / (n - 1)), to)``)."""
    n = int(n)
    start, stop = float(start), float(stop)
    if n < 1:
        raise ValueError('length.out must be positive')
    if n == 1:
        return np.array([start])
    if n == 2:
        return np.array([start, stop])
    if start == stop:
        return np.full(n, start)
    step = (stop - start) / (n - 1)
    return np.array([start] + [start + k * step for k in range(1, n - 1)] + [stop])


def r_hue_pal_cl(n, c=100., l=65.):
    """``scales::hue_pal(h = c(0, 360) + 15, c = c, l = l)(n)`` (farver polar Luv).

    Same hue arithmetic as :func:`r_hue_pal`; chroma/luminance are explicit
    (e.g. Monocle2 gene trends use c = 100, l = 60 for points and c = 150,
    l = 45 for curves; out-of-gamut channels are clamped as farver does).
    """
    n = int(n)
    if n < 1:
        raise ValueError('hue palette needs at least one colour')
    hues = r_seq_length_out(15., 375. - 360. / n, n) if n > 1 else np.array([15.])
    return _r_hcl([h - 360. if h >= 360. else h for h in hues], c=float(c), l=float(l))


def r_alpha(colours, alpha):
    """``scales::alpha(colour, alpha)`` for hex colours and one scalar alpha:
    farver encodes alpha as ``double2int(alpha * 255)`` (round half up) and
    returns '#RRGGBBAA' (alpha suffix kept even when FF)."""
    alpha = float(alpha)
    if not 0. <= alpha <= 1.:
        raise ValueError('alpha must be in [0, 1]')
    suffix = f'{int(np.floor(alpha * 255. + .5)):02X}'
    return [r_col2hex(colour)[:7] + suffix for colour in colours]
