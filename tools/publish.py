"""Fill maps/ and checks/ from measured runs: python tools/publish.py RESULTS_FOLDER RUN [RUN ...] [--repeat "RUN RUN"]

A later run replaces an earlier one of the same pair of volumes. Pairs that end in a volume of 23 December 2026 go to
maps/ if a map earns a grade; if none does, only their numbers are listed. All other pairs are checks of the method."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from framemaps import report

DAY = "20261223"
root = Path(__file__).resolve().parent.parent
words = sys.argv[2:]
results, runs = Path(sys.argv[1]), words[:words.index("--repeat")] if "--repeat" in words else words
newest = {}
for run in runs:
    for folder, facts in report.reports_in(results / f"run-{run}"):
        pair = facts["pair"]
        newest[pair["scroll"], pair["old"], pair["new"]] = (Path(folder), facts, run)

shutil.rmtree(root / "maps", ignore_errors=True)
shutil.rmtree(root / "checks", ignore_errors=True)
samples, failed = {}, []
for (scroll, old, new), (folder, facts, run) in sorted(newest.items()):
    wanted = new.startswith(DAY)
    if wanted and not (facts["passed"] and report.whole(folder)):
        failed.append((scroll, old, new, facts))
        continue
    target = root / ("maps" if wanted else "checks") / scroll / f"{old}-{new}"
    target.mkdir(parents=True)
    for file in sorted(folder.iterdir()):
        if wanted or file.name in ("report.json", "summary.md", "blocks.csv"):
            shutil.copy(file, target / file.name)
    entry = folder / "volume_transforms.json"
    if wanted and entry.exists():
        groups = samples.setdefault(scroll, {"sample": {"properties": {"volume_transforms": []}}})
        groups["sample"]["properties"]["volume_transforms"] += json.loads(entry.read_text())

text = ["# Maps", "", "Errors are the median and the 90th percentile over blocks kept out of the fit, in voxels of the "
        "new volume. Grade A: at most 0.3 and 1. Grade B: at most 0.6 and 1.5, good for carrying surfaces and "
        "labels, not for work below a voxel. What misses B is left out.", "",
        report.table(root / "maps"), "## From the finer old volumes", "", "Straight from the volumes with voxels of "
        "2.4 micrometres, which are scans of another day, to the new ones. Errors in voxels of the new volume.", "",
        report.table(root / "maps", finer=True)]
if failed:
    text += ["Measured, but no map earned a grade:", ""]
    for scroll, old, new, facts in failed:
        h = facts["fine_map"]["held_out"]
        text.append(f"- {scroll} {old} to {new}: {h['blocks']} of {h['asked']} held-out blocks found again, "
                    f"fine map {h['median']} / {h['p90']} on those")
text += ["", "## The reserved third", "", "The 3D ink prize reserves the highest third of the old volume, in every reconstruction. Slices of the "
         "new volume from the first number on belong to it at least in part, from the second on entirely.", "",
         "|Scroll|Old volume, from slice|New volume|From slice|", "|---|---|---|---|"]
for _, facts in report.reports_in(root / "maps"):
    q = facts["reserved_third"]
    if facts["pair"]["um_old"] / facts["pair"]["um_new"] < 0.7:
        continue  # the prize counts from the old volume of 8 to 9 micrometres
    text.append(f"|{facts['pair']['scroll']}|{q['old_z_from']:.0f}|{facts['pair']['new']}|"
                f"{q['new_z_from_lowest']:.0f} to {q['new_z_from_highest']:.0f}|")
(root / "maps" / "README.md").write_text("\n".join(text) + "\n")
(root / "maps" / "volume_transforms.json").write_text(json.dumps({"samples": samples}, indent=1, ensure_ascii=False))
text = ["# Checks against the project's own transforms", "", "Pairs for which the Vesuvius Challenge has published a "
        "transform. Apart: distance between their matrix and ours at every block, in voxels of the target volume, "
        "median and largest. The next columns are errors on our held-out blocks, median / 90th percentile.", "",
        "|Scroll|From|To|Apart|Published matrix|Our matrix|Our fine map|", "|---|---|---|---|---|---|---|"]
for _, facts in report.reports_in(root / "checks"):
    q, pair = facts.get("published_map"), facts["pair"]
    held = [q["their_error_on_held_out"] if q else None, facts["matrix"]["held_out"], facts["fine_map"]["held_out"]]
    text.append(f"|{pair['scroll']}|{pair['old']}|{pair['new']}|"
                + (f"{q['apart']['median']:.2f}, {q['apart']['max']:.2f}|" if q else "|")
                + "|".join(f"{h['median']:.2f} / {h['p90']:.2f}" if h else "" for h in held) + "|")
(root / "checks").mkdir(exist_ok=True)
(root / "checks" / "README.md").write_text("\n".join(text) + "\n")
if "--repeat" in sys.argv:  # a second, independent set of runs: how far apart are its maps?
    other = sys.argv[sys.argv.index("--repeat") + 1]
    out = subprocess.run([sys.executable, root / "tools" / "repeat.py", results, " ".join(runs), other], check=True,
                         capture_output=True, text=True).stdout
    (root / "checks" / "REPEAT.md").write_text(
        "# Measured twice\n\nTwo sets of runs that each drew their own blocks. Distance between their fine maps at the places of all "
        "blocks, in voxels of the new volume.\n\n" + out)
front = root / "README.md"
words = front.read_text()
if "<!-- table -->" in words:
    before, rest = words.split("<!-- table -->", 1)
    after = rest.split("<!-- end of table -->", 1)[1]
    front.write_text(before + "<!-- table -->\n" + report.table(root / "maps") + "<!-- end of table -->" + after)
print(f"{len(samples)} scrolls with a single matrix, {len(list((root / 'maps').rglob('fine_map.json')))} fine maps, "
      f"{len(failed)} pairs without a map, {len(list((root / 'checks').rglob('report.json')))} checks")
