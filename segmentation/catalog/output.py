"""Compatibility alias for protocatalog.output."""

import importlib
import runpy
import sys

if __name__ == "__main__":
    runpy.run_module("protocatalog.output", run_name="__main__")
else:
    sys.modules[__name__] = importlib.import_module("protocatalog.output")
