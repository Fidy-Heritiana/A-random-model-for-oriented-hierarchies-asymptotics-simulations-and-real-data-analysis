"""Real hierarchies shipped with the repository (folder ``data/``)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from .trees import Tree, as_tree

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def load_animals() -> Dict:
    """The CHIC hierarchy of 75 animal characteristics: 21 blocks, leaves 1..75."""
    d = json.loads((DATA_DIR / "animals_chic.json").read_text())
    d["blocks"] = [as_tree(b) for b in d["blocks"]]
    return d


def load_guttman() -> Dict[str, Dict]:
    """Hierarchies of three didactics data sets (fraction, TIMSS, ECPE), keyed by
    ``"<data set>/<intensity>"``; each entry has ``blocks`` (trees of item labels)."""
    d = json.loads((DATA_DIR / "guttman_hierarchies.json").read_text())
    for entry in d["hierarchies"].values():
        entry["blocks"] = [as_tree(b) for b in entry["blocks"]]
    return d["hierarchies"]


def all_blocks(entry: Dict) -> List[Tree]:
    return entry["blocks"]
