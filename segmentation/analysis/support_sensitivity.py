"""Compatibility alias for protocatalog.support_sensitivity."""

import importlib
import runpy
import sys

if __name__ == "__main__":
    runpy.run_module("protocatalog.support_sensitivity", run_name="__main__")
else:
    sys.modules[__name__] = importlib.import_module("protocatalog.support_sensitivity")
