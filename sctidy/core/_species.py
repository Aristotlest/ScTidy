"""Species convention: the user-facing value is exactly 'human' or 'mouse'.

Internal resources keep their own keys (KEGG 'hsa'/'mmu', NCBI taxon IDs,
genome builds); :func:`species_info` is the single mapping. Functions whose
behaviour depends on gene-name rules default to :data:`DEFAULT_SPECIES`, a
sentinel that behaves exactly like ``'human'`` but lets :func:`resolve_species`
tell an omitted argument from an explicit ``species='human'``. Only an omitted
species triggers the mouse-like feature-name check, and the check only warns;
the species is never switched automatically.
"""
from pathlib import Path
import os
from sctidy._utils.paths import PACKAGE_DIR
import re
import warnings

SPECIES = ('human', 'mouse')

_INFO = {
    'human': {'kegg': 'hsa', 'taxon_id': 9606, 'genome_build': 'GRCh38', 'ucsc_build': 'hg38',
              'scientific_name': 'Homo sapiens'},
    'mouse': {'kegg': 'mmu', 'taxon_id': 10090, 'genome_build': 'GRCm38', 'ucsc_build': 'mm10',
              'scientific_name': 'Mus musculus'},
}

# Common non-conforming spellings and the value to use instead.
_SUGGEST = {
    'hsa': 'human', 'hs': 'human', 'hg38': 'human', 'hg19': 'human', 'grch38': 'human',
    'homo sapiens': 'human', 'homo_sapiens': 'human', '9606': 'human', 'h': 'human',
    'mmu': 'mouse', 'mm': 'mouse', 'mm10': 'mouse', 'mm39': 'mouse', 'grcm38': 'mouse',
    'grcm39': 'mouse', 'mus musculus': 'mouse', 'mus_musculus': 'mouse', '10090': 'mouse',
    'm': 'mouse',
}

_PACKAGE_PREFIX = str(Path(PACKAGE_DIR).resolve()) + os.sep

# Mouse-like heuristic thresholds (documented in docs/API_PARAMETER_DECISIONS.md).
MIN_SYMBOLS = 10          # Title-case majority is assessed only with >= 10 alphabetic symbols
TITLE_FRACTION = 0.5      # strictly more than half of the alphabetic symbols are Title-case

_ALPHA = re.compile(r'^[A-Za-z][A-Za-z0-9.\-]*$')
_ENSEMBL = re.compile(r'^ENS[A-Z]*G\d+(\.\d+)?$')
_TITLE = re.compile(r'^[A-Z][a-z0-9.\-]*[a-z][a-z0-9.\-]*$')


class _DefaultSpecies(str):
    """'human' that remembers it was not passed explicitly."""

    __slots__ = ()

    def __new__(cls):
        return super().__new__(cls, 'human')

    def __reduce__(self):
        return (_DefaultSpecies, ())


DEFAULT_SPECIES = _DefaultSpecies()


def check_species(species, *, param='species'):
    """Validate and return a plain 'human'/'mouse' string."""
    if isinstance(species, str) and str(species) in SPECIES:
        return str(species)
    key = species.strip().lower() if isinstance(species, str) else str(species)
    hint = _SUGGEST.get(key)
    message = f"{param} must be 'human' or 'mouse'; got {species!r}"
    if hint is not None:
        message += f"; use {param}={hint!r}"
    raise ValueError(message)


def species_info(species):
    """KEGG code, NCBI taxon ID and genome builds for a species."""
    return dict(_INFO[check_species(species)])


def kegg_code(species):
    """'hsa' or 'mmu' (also the internal annotation-database key)."""
    return _INFO[check_species(species)]['kegg']


def species_from_code(code):
    """Inverse of :func:`kegg_code` for internal keys ('hsa' -> 'human')."""
    for name, info in _INFO.items():
        if info['kegg'] == code:
            return name
    raise ValueError(f'unknown internal species key {code!r}')


def mouse_like(features):
    """Return a short reason string if feature names look mouse-like, else None.

    Mouse-like means (a) at least ``MIN_SYMBOLS`` alphabetic symbols (Ensembl
    IDs and names not starting with a letter are ignored) of which strictly
    more than ``TITLE_FRACTION`` are Title-case ('Actb'), and/or (b) at least
    one ``^mt-`` gene with no ``^MT-`` gene.
    """
    names = [str(x) for x in features if isinstance(x, str)]
    reasons = []
    if any(x.startswith('mt-') for x in names) and not any(x.startswith('MT-') for x in names):
        reasons.append("'mt-' genes without 'MT-' genes")
    symbols = [x for x in names if _ALPHA.match(x) and not _ENSEMBL.match(x)]
    if len(symbols) >= MIN_SYMBOLS:
        title = sum(bool(_TITLE.match(x)) for x in symbols)
        if title > TITLE_FRACTION * len(symbols):
            reasons.append(f'{title}/{len(symbols)} alphabetic symbols are Title-case')
    return '; '.join(reasons) or None


def feature_names(data):
    """var_names of an AnnData/sctidy_object (None for anything else)."""
    adata = getattr(data, '_adata', data)
    return getattr(adata, 'var_names', None)


def resolve_species(species, features=None, *, caller):
    """Validate ``species``; warn when it was omitted and features look mouse-like.

    ``features`` may be any iterable of feature names (or a callable returning
    one, evaluated only when the check runs). Returns a plain str.
    """
    if species is DEFAULT_SPECIES:
        if features is not None:
            values = features() if callable(features) else features
            reason = mouse_like(values)
            if reason:
                warnings.warn(
                    f"{caller}: species was not given and defaults to 'human', but the feature "
                    f"names look mouse-like ({reason}). Pass species='mouse' for mouse data, or "
                    "species='human' to confirm human and skip this check.",
                    UserWarning, skip_file_prefixes=(_PACKAGE_PREFIX,))
        return 'human'
    return check_species(species)
