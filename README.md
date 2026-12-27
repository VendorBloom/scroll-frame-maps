# Scroll frame maps

On 23 December 2026 the Vesuvius Challenge published new reconstructions of its scrolls. Surfaces, predictions, centre lines and tracks made before that day lie in the frame of the older volumes. Used as they are in a new volume, the same coordinates are 6 to 40 voxels away from the right place, typically 25.

Here are maps between the two frames, in both directions, for all 19 scrolls that have both, each checked on layers kept out of the fit, and a small tool that carries surfaces and points across. AI agents (Claude) did this work for the owner of this account.

![A published surface in the old volume, in the new volume at the same coordinates, and carried through the map](docs/proof.png)

## The old 8.64 µm volumes are wound like a screw

![Height error of every block along one turn of the scan](docs/helix.png)

Every dot is one small block, matched between the old and the new volume. In all ten old volumes at 8.64 µm (and in PHerc0306B, among the checks), places sit up to 1.5 voxels too high or too low, depending on where they lie on the screw line of the scan: the error grows by 1.6 to 2.9 voxels along one turn of 1,050 slices, then jumps back. The new volumes are also 0.33 percent taller, which fits a helical scan first reconstructed with slightly too small a pitch. Surfaces traced on these old volumes carry the same tear.

No matrix can hold a screw: the best one stays 0.8 to 1.2 voxels off in nine of these ten scrolls. The fine maps contain it. The old 9.36 µm volumes have no such tear (though the new ones are 0.27 percent taller), but three of them lack slices: one in PHerc0125, one in PHerc0257 and three in PHerc0211, exactly 4,994 slices apart. The slices themselves confirm it.

## The maps

<!-- table -->
|Scroll|Old volume|New volume|No map|Slices stretched|One matrix|Fine map|Seen in the old volume|
|---|---|---|---|---|---|---|---|
|PHerc0009B|20250521125136|20261223152530|13.7|13.2|0.96 / 1.38 **left out**|0.12 / 0.34 **A**|screw, -1.4 to +1.3|
|PHerc0125|20250821151825|20261223220532|32.1|47.2|0.31 / 1.19 **B**|0.07 / 0.31 **A**|one slice lost after 10485|
|PHerc0139|20250728140407|20261223220525|27.5|26.9|0.23 / 1.61 **left out**|0.11 / 0.42 **A**||
|PHerc0175B|20250521125822|20261223152650|22.2|23.3|0.91 / 1.54 **left out**|0.13 / 0.39 **A**|screw, -1.2 to +1.4|
|PHerc0191|20250821151635|20261223220531|29.6|22.5|0.17 / 1.18 **B**|0.08 / 0.40 **A**||
|PHerc0211|20250821151803|20261223201402|30.5|299.9|0.33 / 0.91 **B**|0.07 / 0.24 **A**|one slice lost after 4993, one slice lost after 9987, one slice lost after 14981|
|PHerc0257|20250821151750|20261223202814|26.8|36.3|0.28 / 0.57 **A**|0.06 / 0.17 **A**|one slice lost after 9491|
|PHerc0268|20251110183117|20261223214137|19.0|27.1|1.10 / 1.64 **left out**|0.25 / 0.76 **A**|screw, -1.2 to +1.2|
|PHerc0343|20250521140437|20261223155043|23.9|24.5|0.88 / 1.42 **left out**|0.15 / 0.38 **A**|screw, -1.4 to +1.5|
|PHerc0343P|20250521134555|20261223151716|5.9|5.9|0.46 / 1.22 **B**|0.06 / 0.21 **A**|screw, -0.9 to +0.7|
|PHerc0358|20250821151737|20261223203033|16.0|161.7|0.66 / 2.10 **left out**|0.19 / 0.69 **A**||
|PHerc0483A|20250521140913|20261223153213|25.5|25.5|0.84 / 1.45 **left out**|0.13 / 0.35 **A**|screw, -1.3 to +1.4|
|PHerc0490A|20250521151210|20261223153121|16.8|16.8|0.80 / 1.44 **left out**|0.13 / 0.31 **A**|screw, -1.2 to +1.4|
|PHerc0490B|20250521151215|20261223160523|13.7|14.2|1.17 / 1.80 **left out**|0.14 / 0.53 **A**|screw, -1.4 to +1.3|
|PHerc0813|20250821151723|20261223203449|24.6|20.5|0.17 / 0.45 **A**|0.06 / 0.15 **A**||
|PHerc0814|20250804134230|20261223201937|27.1|322.5|0.26 / 0.54 **A**|0.08 / 0.19 **A**||
|PHerc1203|20250820131727|20261223201356|22.9|18.1|0.23 / 0.83 **A**|0.09 / 0.27 **A**||
|PHerc1218|20250521120456|20261223210333|39.0|39.9|0.93 / 1.48 **left out**|0.13 / 0.46 **A**|screw, -1.3 to +1.4|
|PHerc1447|20250521151220|20261223111419|3821.5|3705.2|5.97 / 12.79 **left out**|0.48 / 1.07 **B**|screw, -1.2 to +1.3|
|PHerc1447|20250521151220|20261223155235|39.9|40.4|0.86 / 1.40 **left out**|0.12 / 0.34 **A**|screw, -1.3 to +1.4|
<!-- end of table -->

Errors are in voxels of the new volume, median / 90th percentile over 458 to 480 held-out blocks per scroll.

- **No map:** old coordinates used as they are. **Slices stretched:** the obvious guess, old slices spread evenly over the new slice count.
- **One matrix:** the catalogue's own `volume_transforms` form, both directions. **Fine map:** matrix, smooth bend and screw.
- **Grade A:** at most 0.3 and 1. **Grade B:** at most 0.6 and 1.5, good for carrying surfaces and labels, not for work below a voxel. What misses B is left out; `framemaps entry` still writes such a matrix. Between volumes of one voxel size its error runs along the sheets: carried surfaces stay 0.05 to 0.16 voxel (median) from theirs.

`maps/volume_transforms.json` has the matrices of grade A and B, nested as in `metadata.json`. Each folder adds `fine_map.json`, transform files for `vc_render_tifxyz --affine`, every measured block and all numbers. [maps/README.md](maps/README.md) has four more maps, straight from the 2.4 µm volumes, and says where the highest third, reserved by the 3D ink prize, begins in the new volumes.

## Use

```bash
git clone https://github.com/VendorBloom/scroll-frame-maps && cd scroll-frame-maps && pip install .
MAP=maps/PHerc1447/20250521151220-20261223155235/fine_map.json

framemaps carry $MAP my_surface my_surface_new     # a tifxyz folder; --back for new to old
framemaps carry $MAP umbilicus.json new.json       # centre line, VC3D points, or a table of points

# repeat a scroll from the public bucket: 10 minutes on 4 cores, 10 GB read, no account needed
framemaps find PHerc1447 --old 20250521151220 --new 20261223155235
```

## How it works

Both volumes are laid over each other coarsely, trying flips and turns if need be; then 2,400 blocks of 64³ voxels in 40 layers are matched at full resolution by phase correlation. Every fifth layer is set aside. Matrix, bend and screw are fitted to the others.

## How it was checked

- **Layers kept out:** the table. No block is dropped for disagreeing, and a map that loses part of its scroll gets no grade.
- **Measured twice:** fine maps from two separate draws of blocks are 0.03 to 0.12 voxel apart (median, [checks/REPEAT.md](checks/REPEAT.md)).
- **Published surfaces:** [maps/SURFACES.md](maps/SURFACES.md). CT read along the normals of surfaces from seven scrolls correlates 0.94 to 0.97 between old and new volume through the fine maps, at most 0.43 without a map.
- **The project's own transforms:** [checks/README.md](checks/README.md). For PHerc0125 and PHerc0306B (volumes of 2 December) our matrix and the published one are 0.13 and 0.29 voxel apart (median). No single matrix fits PHerc0172: the published one leaves a median of 3.4 voxels, our best one 2.2.
- **Made-up volumes:** shifts, stretch, tilt, turns, flips and a lost slice are found to 0.1 voxel, unrelated volumes are refused (`pytest tests`).

## Limits

- Outermost windings are the hardest: over the outer fifth of the blocks the median error is 0.07 to 0.58 voxel.
- Close to the jump of the screw (3 percent of a turn), a carried point can be 3 voxels off in height.
- PHerc1447 has a second new volume from another scan (20261223111419). The best matrix is 6 voxels off there, the fine map earns grade B.
- Nothing was rendered for ink, and nothing here shows writing.

## Credit

CT data: Vesuvius Challenge open data, CC BY-NC 4.0. The file forms and the idea of matching blocks by phase correlation follow the project's [volume registration](https://github.com/ScrollPrize/villa/tree/main/foundation/volume-registration) (MIT); packed volumes are read with [vc-delta3d](https://github.com/ScrollPrize/vc-delta3d) (MIT). Our code: MIT.
