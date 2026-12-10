"""Compatibility alias for protocatalog.event_overlap."""

import importlib
import runpy
import sys

if __name__ == "__main__":
    runpy.run_module("protocatalog.event_overlap", run_name="__main__")
else:
    sys.modules[__name__] = importlib.import_module("protocatalog.event_overlap")
