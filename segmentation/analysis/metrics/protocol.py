"""Compatibility alias for catalog run input schemas."""

import sys
from protocatalog import protocol

sys.modules[__name__] = protocol
