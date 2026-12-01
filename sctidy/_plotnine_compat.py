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
