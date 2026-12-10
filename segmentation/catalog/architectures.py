"""Compatibility alias for protocatalog.architectures."""

import importlib
import runpy
import sys

if __name__ == "__main__":
    runpy.run_module("protocatalog.architectures", run_name="__main__")
else:
    sys.modules[__name__] = importlib.import_module("protocatalog.architectures")
