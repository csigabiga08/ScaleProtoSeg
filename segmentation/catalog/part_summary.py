"""Compatibility alias for protocatalog.part_summary."""

import importlib
import runpy
import sys

if __name__ == "__main__":
    runpy.run_module("protocatalog.part_summary", run_name="__main__")
else:
    sys.modules[__name__] = importlib.import_module("protocatalog.part_summary")
