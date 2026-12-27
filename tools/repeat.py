"""How far apart are the fine maps of two independent sets of runs? python tools/repeat.py RESULTS "7 8 9" "11 12 13"

Every run draws its own blocks at random, so two maps of the same pair share next to no measurement. Distances are taken
at the blocks of both, in voxels of the new volume."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from framemaps import report
from framemaps.bend import FineMap


def newest(results, runs):
    found = {}
    for run in runs.split():
        for folder, facts in report.reports_in(Path(results) / f"run-{run}"):
            if (Path(folder) / "fine_map.json").exists() and report.whole(folder):
                found[facts["pair"]["scroll"], facts["pair"]["old"], facts["pair"]["new"]] = Path(folder)
    return found


first, second = (newest(sys.argv[1], runs) for runs in sys.argv[2:4])
print("|Scroll|Old volume|New volume|Median|99 percent within|\n|---|---|---|---|---|")
middles = []
for key in sorted(first.keys() & second.keys()):
    maps, places = [], []
    for folder in (first[key], second[key]):
        maps.append(FineMap.read(json.loads((folder / "fine_map.json").read_text())))
        with open(folder / "blocks.csv") as f:
            places += [[float(r[k]) for k in ("old_z", "old_y", "old_x")] for r in csv.DictReader(f) if not r["refused"]]
    apart = np.linalg.norm(maps[0].there(places) - maps[1].there(places), axis=1)
    middles.append(np.median(apart))
    print("|" + "|".join(key) + f"|{np.median(apart):.2f}|{np.percentile(apart, 99):.2f}|")
print(f"\nmedians from {min(middles):.2f} to {max(middles):.2f} voxel over {len(middles)} pairs")
