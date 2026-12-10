"""Compatibility alias for protocatalog.reference_tables."""

import importlib
import runpy
import sys

if __name__ == "__main__":
    runpy.run_module("protocatalog.reference_tables", run_name="__main__")
else:
    sys.modules[__name__] = importlib.import_module("protocatalog.reference_tables")
