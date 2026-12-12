# R plotting palettes and colour arithmetic (scales, farver, viridisLite, RColorBrewer, grDevices)

`sctidy/_rplot_scales.py` reproduces, without an R runtime, the colour and label rules
that ggplot2 plots use through scales, so the Seurat/monocle/enrichplot plot ports match
R colours byte for byte. It is checked against R by
`tests/plotting/test_seurat_umap_dotplot_r_oracle.py` and the plot oracles of its callers.

| Upstream (version) | Licence (installed DESCRIPTION) | Used in `plotting/_rplot_scales.py` | Files here |
| --- | --- | --- | --- |
| scales 1.4.0 (CRAN) | `MIT + file LICENSE` (YEAR 2025, COPYRIGHT HOLDER scales authors) | `colour_ramp`, `hue_pal`, `rescale` rules (re-implemented) | `scales-DESCRIPTION`, `scales-LICENSE`, `scales-MIT.txt` |
| farver 2.1.2 (CRAN) | `MIT + file LICENSE` (YEAR 2018, COPYRIGHT HOLDER Thomas Lin Pedersen) | sRGB/XYZ/Lab/polar-Luv conversion constants and order (re-implemented) | `farver-DESCRIPTION`, `farver-LICENSE`, `farver-MIT.txt` |
| viridisLite 0.4.2 (CRAN) | `MIT + file LICENSE` (YEAR 2015, COPYRIGHT HOLDER Simon Garnier) | `R_VIRIDIS_256`, `R_PLASMA_256` colour tables (copied values) | `viridisLite-DESCRIPTION`, `viridisLite-LICENSE`, `viridisLite-MIT.txt` |
| RColorBrewer 1.1-3 (CRAN; ColorBrewer palettes by Cynthia A. Brewer) | `Apache License 2.0` | `R_BREWER_BLUES_5`, `R_BREWER_REDS_5` (copied values) | `RColorBrewer-DESCRIPTION`, `Apache-2.0.txt` |
| R grDevices (R 4.6.2) | GPL-2 \| GPL-3 (R) | `hcl.colors` palette parameters, `hcl.pals()`, the 657 `colors()` names | scTidy `LICENSE` (GPL-3) |

The `*-MIT.txt` files are R's installed MIT template completed with the upstream
YEAR/COPYRIGHT HOLDER fields; `Apache-2.0.txt` is R's copy of the Apache License 2.0.
The 4.6.2-reference versions (scales 1.4.0, farver 2.1.2, viridisLite 0.4.3,
RColorBrewer 1.1-3) declare the same licences. The MIT notices must be retained with
the copied tables. This notice is not a legal opinion.
