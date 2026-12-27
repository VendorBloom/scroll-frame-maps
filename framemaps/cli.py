"""python -m framemaps ...: list the scrolls, find a map, carry surfaces and points across."""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

from . import catalogue, report, surfaces
from .register import Settings, find, swap_axes


def pick(meta, scroll, old=None, new=None):
    """The two volumes of a scroll to connect: the ones named, or the newest and the one most surfaces lie on."""
    sample = meta["samples"][scroll]
    have = catalogue.volumes(sample)
    new = new or max(have)
    if old is None:
        older = [v for v in have if v < new and have[v]["um"] and abs(have[v]["um"] / have[new]["um"] - 1) < 0.2] or \
                [v for v in have if v < new]
        old = max(older, key=lambda v: (sum(map(bool, catalogue.made_on(sample, v))), v))
    a, b = have[old], have[new]
    return {"scroll": scroll, "old": old, "new": new, "old_url": a["small_url"], "new_url": b["small_url"],
            "old_name": a["url"].rstrip("/").split("/")[-1], "new_name": b["url"].rstrip("/").split("/")[-1],
            "um_old": a["um"], "um_new": b["um"]}


def run_find(args):
    from .stores import open_levels

    pair = pick(catalogue.load(args.catalogue), args.scroll, args.old, args.new)
    known = catalogue.transforms(catalogue.load(args.catalogue)["samples"][args.scroll])
    published = known.get((pair["old"], pair["new"]), (None,))[0]
    print(f"{args.scroll}: {pair['old_name']} to {pair['new_name']}", flush=True)
    a, b = open_levels(pair["old_url"]), open_levels(pair["new_url"])
    pair["old_shape"], pair["new_shape"] = list(a[0].shape), list(b[0].shape)
    result = find(a, b, pair["um_old"], pair["um_new"],
                  Settings(slabs=args.layers, per_slab=args.blocks, seed=args.seed, threads=args.threads),
                  say=lambda text: print(text, flush=True))
    read = sum(v.files.bytes for v in (a[0], b[0])) / 1e6
    folder = os.path.join(args.out, args.scroll, f"{pair['old']}-{pair['new']}")
    facts = report.write(result, pair | {"megabytes_read": round(read)}, folder, published)
    print(report.summary(facts))
    print(f"written to {folder}")
    return 0 if facts["passed"] else 2


def run_pairs(args):
    rows = catalogue.pairs(catalogue.load(args.catalogue), args.day)
    print("scroll      old volume      new volume      micrometres    map published  made on the old volume")
    for r in rows:
        print(f"{r['scroll']:<11} {r['old']}  {r['new']}  {r['um_old']:<6} {r['um_new']:<6}  "
              f"{'yes' if r['published'] else 'no':<13}  {r['surfaces']} surfaces" + "".join(f", {k}" for k in r["predictions"]))
    if args.dump:
        # What the catalogue says about these scrolls, without the long lists of surfaces.
        out = {"pairs": rows, "scrolls": {}}
        for name, sample in catalogue.load(args.catalogue)["samples"].items():
            have, segments = catalogue.volumes(sample), catalogue.by_id(sample.get("segments"))
            if any(v >= "20261130" for v, _ in catalogue.by_id(sample.get("volumes"))):
                out["scrolls"][name] = {"sample": sample.get("sample"), "volumes": sample.get("volumes"),
                                        "surfaces": len(segments), "one_surface": segments[:1],
                                        "made_on": {v: catalogue.made_on(sample, v) for v in have}}
        with open(args.dump, "w") as f:
            json.dump(out, f, indent=1, ensure_ascii=False)
    return 0


def run_carry(args):
    try:
        through = surfaces.load_map(args.map, args.old, args.new)
    except ValueError as problem:
        sys.exit(f"framemaps: {problem}")
    if args.back:
        through = through.turned()
    if os.path.isdir(args.source):
        done = surfaces.carry_surface(through, args.source, args.target)
    else:
        done = {"points": surfaces.carry_points(through, args.source, args.target, args.order)}
    print(json.dumps(done | {"from": through.start, "to": through.end, "fine": through.fine is not None}))
    return 0


def run_entry(args):
    """The single matrix of a measured scroll in the catalogue's form, also where it misses the limits."""
    with open(args.report) as f:
        facts = json.load(f)
    m, h = swap_axes(facts["matrix"]["xyz_old_to_new"]), facts["matrix"]["held_out"]
    with open(args.target, "w") as f:
        json.dump(catalogue.entries(facts["pair"]["old"], facts["pair"]["new"], m), f, indent=2, ensure_ascii=False)
    print(f"held-out error of this single matrix: median {h['median']}, 90th percentile {h['p90']} voxels"
          + ("" if facts["matrix"]["grade"] else "; that misses our limits, the fine map is closer"))
    return 0


def run_trial(args):
    from . import trial

    trial.run(args.folder, [os.path.dirname(p) for p in sorted(glob.glob(os.path.join(args.folder, "**", "fine_map.json"),
                                                            recursive=True))], args.catalogue)
    return 0


def run_table(args):
    print(report.table(args.folder), end="")
    return 0


def run_picture(args):
    from . import picture

    if args.show:
        picture.make(args.folder, args.show, args.target, args.catalogue)
    else:
        picture.helix(args.folder, args.target)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="framemaps", description=__doc__)
    parser.add_argument("--catalogue", help="a copy of metadata.min.json (default: the live one)")
    commands = parser.add_subparsers(required=True)

    c = commands.add_parser("pairs", help="scrolls that got a volume on a day, and whether a map is published")
    c.add_argument("--day", default="20261223")
    c.add_argument("--dump", help="also write what the catalogue says about these scrolls to this file")
    c.set_defaults(run=run_pairs)

    c = commands.add_parser("find", help="find and check the map of one scroll")
    c.add_argument("scroll")
    c.add_argument("--old", help="volume id (default: the older volume most surfaces lie on)")
    c.add_argument("--new", help="volume id (default: the newest)")
    c.add_argument("--out", default="out")
    c.add_argument("--layers", type=int, default=Settings.slabs)
    c.add_argument("--blocks", type=int, default=Settings.per_slab, help="blocks per layer")
    c.add_argument("--seed", type=int, default=1)
    c.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    c.set_defaults(run=run_find)

    c = commands.add_parser("carry", help="carry a tifxyz folder, or a file of points, through a map")
    c.add_argument("map", help="fine_map.json, volume_transforms.json or a transform file")
    c.add_argument("source")
    c.add_argument("target")
    c.add_argument("--old", help="from this volume id, if the map file holds several")
    c.add_argument("--new", help="to this volume id")
    c.add_argument("--back", action="store_true", help="use the map the other way round")
    c.add_argument("--order", default="xyz", choices=["xyz", "zyx"], help="columns of a points table")
    c.set_defaults(run=run_carry)

    c = commands.add_parser("entry", help="write the single matrix of a scroll in the catalogue's form")
    c.add_argument("report", help="report.json of the scroll")
    c.add_argument("target")
    c.set_defaults(run=run_entry)

    c = commands.add_parser("trial", help="try the maps under a folder on published surfaces of the old volumes")
    c.add_argument("folder")
    c.set_defaults(run=run_trial)

    c = commands.add_parser("table", help="the result table of all reports under a folder")
    c.add_argument("folder")
    c.set_defaults(run=run_table)

    c = commands.add_parser("picture", help="the proof picture from the reports under a folder, or without --show the "
                                            "picture of the helix (needs matplotlib)")
    c.add_argument("folder")
    c.add_argument("target")
    c.add_argument("--show", nargs="+", help="scrolls whose windows are drawn")
    c.set_defaults(run=run_picture)

    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
