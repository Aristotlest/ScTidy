"""Local free-facet scale preservation for plotnine 0.15.1 draw -> save.
No upstream global monkeypatch. plotnine imports remain lazy.
"""
from copy import deepcopy


def stacked_plots(plots):
    """Native vertical composition with reliable repeated draw/save."""
    from plotnine.composition import Stack

    class StableStack(Stack):
        def save(self,filename,format=None,dpi=None,**kwargs):
            figure=self.draw()
            figure.savefig(filename,format=format,dpi=dpi)

    return StableStack(plots)


def _preserved_facet(base, *args, **kwargs):
    from plotnine.scales.scales import Scales

    class PanelScales(Scales):
        def __deepcopy__(self, memo):
            result=type(self)()
            memo[id(self)]=result
            list.extend(result,[deepcopy(x,memo) for x in self])
            return result

    class PreservedFacet(base):
        def init_scales(self,layout,x_scale=None,y_scale=None):
            result=super().init_scales(layout,x_scale,y_scale)
            for axis in ('x','y'):
                if hasattr(result,axis):
                    scales=PanelScales()
                    list.extend(scales,getattr(result,axis))
                    setattr(result,axis,scales)
            return result

    return PreservedFacet(*args,**kwargs)


def free_facet_wrap(*args, **kwargs):
    from plotnine.facets.facet_wrap import facet_wrap
    return _preserved_facet(facet_wrap,*args,**kwargs)


def free_facet_grid(*args, **kwargs):
    from plotnine.facets.facet_grid import facet_grid
    return _preserved_facet(facet_grid,*args,**kwargs)


# Shared look of the scTidy figures: white panel, thin black frame, no grid, black tick labels,
# plain strips; the scales, legends and drawn data stay those of the matching R function.
INK = '#1a1a1a'
STRIP_FILL = '#f2f2f2'


def theme_sctidy(base_size=11, *, frame=True, grid=False):
    """plotnine theme for scTidy plots (appearance only; never changes data, scales or legends).

    ``frame``: thin black panel border (False: left and bottom axis lines only).
    ``grid``: light major grid lines on both axes.
    """
    from plotnine import (element_blank, element_line, element_rect, element_text, theme,
                          theme_bw)
    small = base_size * 0.9
    look = theme_bw(base_size=base_size) + theme(
        text=element_text(color=INK),
        axis_text=element_text(size=small, color=INK),
        axis_title=element_text(size=base_size, color=INK),
        axis_ticks=element_line(color=INK, size=0.4),
        axis_ticks_length=3,
        panel_grid=element_blank(),
        panel_border=element_rect(color=INK, fill='none', size=0.6) if frame else element_blank(),
        strip_background=element_rect(fill=STRIP_FILL, color=INK, size=0.6),
        strip_text=element_text(size=small, color=INK, weight='bold'),
        legend_title=element_text(size=small, color=INK),
        legend_text=element_text(size=small, color=INK),
        legend_key=element_blank(),
        legend_background=element_blank(),
        plot_title=element_text(size=base_size * 1.15, color=INK, ha='left', weight='bold'),
        plot_background=element_rect(fill='white', color='white'))
    if not frame:
        look = look + theme(axis_line=element_line(color=INK, size=0.5))
    if grid:
        look = look + theme(panel_grid_major=element_line(color='#e6e6e6', size=0.4))
    return look
