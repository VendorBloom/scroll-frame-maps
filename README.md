# Scroll frame maps

On 23 December 2026 the Vesuvius Challenge published new reconstructions of its scrolls. Surfaces, predictions, centre lines and tracks made before that day lie in the frame of the older volumes. Used as they are in a new volume, the same coordinates are typically 13 to 35 voxels away from the right place.

Here are maps between the two frames for 19 scrolls, each checked on layers of the scroll that were kept out of the fit and tried on published surfaces, and a small tool that carries surfaces and points across. AI agents (Claude) did this work for the owner of this account.

![A published surface in the old volume, in the new volume at the same coordinates, and carried through the map](docs/proof.png)

## The old 8.64 µm volumes are wound like a screw

![Height error of every block along one turn of the scan](docs/helix.png)

Every dot is one small block of a scroll, matched between the old and the new volume. In all ten old volumes at 8.64 µm, places sit up to 1.5 voxels too high or too low. How much depends on where they lie on the screw line of the scan: the error grows along one turn of 1,050 slices, then jumps back by more than two voxels. That is what one expects of a helical scan reconstructed with a pitch 0.33 percent too small. Surfaces traced on these volumes carry the same tear.

No matrix can hold a screw: the best one stays 0.8 to 1.1 voxels off in most of these scrolls. The fine maps contain it. The old 9.36 µm volumes are smooth, but three of them lack one slice, which the maps found and the slices themselves confirm.

## The maps

<!-- table -->
<!-- end of table -->

Errors are in voxels of the new volume, median / 90th percentile over 450 to 480 held-out blocks per scroll.

- **No map:** old coordinates used as they are. **Slices stretched:** the obvious guess, old slices spread evenly over the new slice count.
- **One matrix:** the catalogue's own `volume_transforms` form, both directions. **Fine map:** matrix, smooth bend and screw.
- **Grade A:** at most 0.3 and 1. **Grade B:** at most 0.6 and 1.5, good for carrying surfaces and labels, not for work below a voxel. What misses B is left out. `framemaps entry` writes such a matrix if you want it: on published surfaces it stays about 0.1 voxel from the sheet, because its error runs along the sheets.

`maps/volume_transforms.json` has the matrices of grade A and B, nested as in `metadata.json`. Each folder adds `fine_map.json`, transform files for `vc_render_tifxyz --affine`, every measured block and all numbers. [maps/README.md](maps/README.md) has five more maps, straight from the 2.2 to 2.4 µm volumes, and says where the highest third, reserved by the 3D ink prize, begins in the new volumes.

## Use

```bash
pip install git+https://github.com/VendorBloom/scroll-frame-maps
MAP=maps/PHerc1447/20250521151220-20261223155235/fine_map.json

framemaps carry $MAP my_surface my_surface_new     # a tifxyz folder; --back for new to old
framemaps carry $MAP umbilicus.json new.json       # centre line, VC3D points, or a table of points

# repeat a scroll from the public bucket: 10 minutes on 4 cores, 10 GB read, no account needed
framemaps find PHerc1447 --old 20250521151220 --new 20261223155235
```

## How it works

Both volumes are laid over each other coarsely (every flip and turn is tried if the plain guess fails), then 2,400 blocks of 64³ voxels in 40 layers are matched at full resolution by phase correlation. Every fifth layer is set aside. Matrix, bend and screw are fitted to the others, and which terms are used is decided by leaving out fitted layers in turn.

## How it was checked

- **Layers kept out:** the table. No block is dropped for disagreeing with a map. The published numbers come from blocks drawn anew after the method was settled.
- **Published surfaces:** [maps/SURFACES.md](maps/SURFACES.md). CT read along the normals of surfaces from seven scrolls correlates 0.95 to 0.97 between old and new volume through the fine maps, 0.01 to 0.43 without a map.
- **The project's own transforms:** [checks/README.md](checks/README.md). For PHerc0125 and PHerc0306B (volumes of 2 December) our matrix and the published one are 0.14 and 0.25 voxel apart (median). No single matrix fits PHerc0172: the published one leaves a median of 3.4 voxels, our best one 2.2.
- **Made-up volumes:** shifts, stretch, tilt, turns, flips and a lost slice are found to 0.1 voxel, unrelated volumes are refused (`pytest tests`).

## Limits

- Outermost windings are the hardest: see `outer_windings` in each `report.json`.
- Within about 3 percent of a turn from the jump of the screw, a carried point can be up to 3 voxels off in height.
- PHerc1447 has a second new volume, from another scan (20261223111419). We could not match its lowest sixth, so it has no map here.
- For volumes not listed here, chain with the project's own transforms.
- Nothing was rendered for ink, and nothing here shows writing.

## Credit

CT data: Vesuvius Challenge open data, CC BY-NC 4.0. The file forms and the idea of matching blocks by phase correlation follow the project's [volume registration](https://github.com/ScrollPrize/villa/tree/main/foundation/volume-registration) (MIT); packed volumes are read with [vc-delta3d](https://github.com/ScrollPrize/vc-delta3d) (MIT). Our code: MIT.
