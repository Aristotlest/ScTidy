"""Private Scrublet 0.2.3 scoring closure; see NOTICE."""
# Fail on incomplete builds rather than silently changing the default algorithm.
from ._annoy import AnnoyIndex
from .scrublet import Scrublet

__version__ = "0.2.3"
ANNOY_VERSION = "1.17.3"
