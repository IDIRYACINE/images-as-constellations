#!/usr/bin/env python3
"""Training entrypoint for the StarStem paper.

Registers the model families used in the paper, then runs drivers/vision/main.py unchanged:
  sr_<bb>[_in...]            pretrained / from-scratch CNN backbones, with or without constellation input
  star_gnn / star_cellgnn / star_hgnn   star-graph networks on the constellation
  hys_* / hyp_*              StarStem (pretrained stem + star-graph network) and its controls
  hys_<bb>_cellgnn_coarse    StarStem-C
"""

from __future__ import annotations

import os
import sys

_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import models.backbones.net  # noqa: F401,E402
import models.stargraph.net  # noqa: F401,E402
import models.hybrid.net  # noqa: F401,E402
import models.hybrid.coarse  # noqa: F401,E402
from drivers.vision.main import main  # noqa: E402

if __name__ == "__main__":
    main()
