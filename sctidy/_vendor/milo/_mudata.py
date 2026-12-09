"""Minimal stand-in for ``mudata.MuData`` used by the vendored Milo closure.

The vendored functions only need a container of named AnnData modalities:
``MuData({name: adata, ...})``, ``mdata[name]``, ``mdata.mod`` and
``isinstance(data, MuData)``. No MuData file I/O, axis handling or global
obs/var are provided. Added by scTidy (not part of pertpy).
"""


class MuData:
    """Dict-backed container of modalities, keyed by modality name."""

    def __init__(self, mod):
        self.mod = dict(mod)

    def __getitem__(self, key):
        return self.mod[key]

    def __setitem__(self, key, value):
        self.mod[key] = value

    def __contains__(self, key):
        return key in self.mod
