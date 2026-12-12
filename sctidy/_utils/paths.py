"""Location of the sctidy package directory.

``PACKAGE_DIR`` is the directory of the top-level ``sctidy`` package (bundled R scripts
live in ``PACKAGE_DIR/R``). Warnings that address the caller use
``skip_file_prefixes=SKIP_PACKAGE_FRAMES`` so that frames inside scTidy, such as the
wrappers added by ``single_threaded``, do not shift their location.
"""
import os

PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP_PACKAGE_FRAMES = (PACKAGE_DIR + os.sep,)
