# Scroll frame maps

On 23 December 2026 the Vesuvius Challenge published new reconstructions of its scrolls. Surfaces, predictions, centre lines and tracks made before that day lie in the frame of the older volumes. Used as they are in a new volume, the same coordinates are 13 to 35 voxels away from the right place.

Here are maps between the two frames for 19 scrolls, each checked on layers of the scroll that were kept out of the fit and tried on published surfaces, and a small tool that carries surfaces and points across. AI agents (Claude) did this work for the owner of this account.

![A published surface in the old volume, in the new volume at the same coordinates, and carried through the map](docs/proof.png)

## The old 8.64 µm volumes are wound like a screw

![Height error of every block along one turn of the scan](docs/helix.png)

Every dot is one small block of a scroll, matched between the old and the new volume. In all ten old volumes at 8.64 µm, places sit up to 1.4 voxels too high or too low. How much depends on where they lie on the screw line of the scan: the error grows along one turn of 1,050 slices, then jumps back by more than two voxels. That is what one expects of a helical scan reconstructed with a pitch 0.33 percent too small. Surfaces traced on these volumes carry the same tear.

No matrix can hold a screw: the best one stays 0.8 to 1.1 voxels off in most of these scrolls. The fine maps contain it. The old 9.36 µm volumes are smooth, but three of them lack one slice, which the maps found and the slices themselves confirm.

## The maps

<!-- table -->
|Scroll|Old volume|New volume|No map|Slices stretched|One matrix|Fine map|Seen in the old volume|
|---|---|---|---|---|---|---|---|
|PHerc0009B|20250521125136|20261223152530|13.6|13.1|0.91 / 1.39 **left out**|0.11 / 0.34 **A**|helix, -1.2 to +1.3|
|PHerc0125|20250821151825|20261223220532|32.1|47.4|0.32 / 0.82 **B**|0.07 / 0.28 **A**|one slice lost after 10485|
|PHerc0139|20250728140407|20261223220525|29.4|28.8|0.24 / 1.34 **B**|0.11 / 0.40 **A**||
|PHerc0175B|20250521125822|20261223152650|25.0|25.9|0.92 / 1.55 **left out**|0.13 / 0.41 **A**|helix, -1.2 to +1.4|
|PHerc0191|20250821151635|20261223220531|27.5|21.0|0.19 / 0.99 **A**|0.08 / 0.45 **A**||
|PHerc0211|20250821151803|20261223201402|30.7|300.5|0.34 / 0.88 **B**|0.09 / 0.46 **A**|one slice lost after 14981|
|PHerc0257|20250821151750|20261223202814|24.0|33.9|0.27 / 0.57 **A**|0.06 / 0.19 **A**|one slice lost after 9491|
|PHerc0268|20251110183117|20261223214137|18.6|26.8|1.11 / 1.68 **left out**|0.25 / 0.74 **A**|helix, -1.2 to +1.3|
|PHerc0343|20250521140437|20261223155043|27.1|27.6|0.81 / 1.53 **left out**|0.14 / 0.38 **A**|helix, -1.3 to +1.4|
|PHerc0343P|20250521134555|20261223151716|5.9|5.9|0.41 / 1.25 **B**|0.05 / 0.20 **A**|helix, -0.8 to +0.9|
|PHerc0358|20250821151737|20261223203033|16.4|152.3|0.63 / 2.12 **left out**|0.19 / 0.63 **A**||
|PHerc0483A|20250521140913|20261223153213|25.5|25.5|0.85 / 1.45 **left out**|0.14 / 0.36 **A**|helix, -1.4 to +1.4|
|PHerc0490A|20250521151210|20261223153121|16.1|16.1|0.86 / 1.40 **left out**|0.14 / 0.33 **A**|helix, -1.1 to +1.4|
|PHerc0490B|20250521151215|20261223160523|13.4|14.0|1.14 / 1.88 **left out**|0.16 / 0.46 **A**|helix, -1.5 to +1.4|
|PHerc0813|20250821151723|20261223203449|22.6|18.7|0.16 / 0.48 **A**|0.07 / 0.16 **A**||
|PHerc0814|20250804134230|20261223201937|27.0|322.4|0.24 / 0.53 **A**|0.09 / 0.20 **A**||
|PHerc1203|20250820131727|20261223201356|22.8|17.9|0.22 / 0.88 **A**|0.09 / 0.26 **A**||
|PHerc1218|20250521120456|20261223210333|32.5|33.6|0.91 / 1.47 **left out**|0.13 / 0.43 **A**|helix, -1.3 to +1.3|
|PHerc1447|20250521151220|20261223155235|34.8|35.3|0.80 / 1.37 **left out**|0.12 / 0.27 **A**|helix, -1.3 to +1.3|
<!-- end of table -->

Errors are in voxels of the new volume, median / 90th percentile over 450 to 480 held-out blocks per scroll.

- **No map:** old coordinates used as they are. **Slices stretched:** the obvious guess, old slices spread evenly over the new slice count.
- **One matrix:** the catalogue's own `volume_transforms` form, both directions. **Fine map:** matrix, smooth bend and screw.
- **Grade A:** at most 0.3 and 1. **Grade B:** at most 0.6 and 1.5, good for carrying surfaces and labels, not for work below a voxel. What misses B is left out.

`maps/volume_transforms.json` has all matrices, nested as in `metadata.json`. Each scroll's folder adds `fine_map.json`, transform files for `vc_render_tifxyz --affine`, every measured block and all numbers. [maps/README.md](maps/README.md) also says where the highest third, reserved by the 3D ink prize, begins in the new volumes.

## Use

```bash
pip install git+https://github.com/VendorBloom/scroll-frame-maps
MAP=maps/PHerc1447/20250521151220-20261223155235/fine_map.json

framemaps carry $MAP my_surface my_surface_new     # a tifxyz folder; --back for new to old
framemaps carry $MAP umbilicus.json new.json       # centre line, VC3D points, or a table of points

# repeat a scroll from the public bucket: 10 minutes on 4 cores, 10 GB read, no account needed
framemaps find PHerc1447 --old 20250521151220 --new 20261223155235 --seed 3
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
- For surfaces on volumes of another resolution, chain with the project's own transforms.
- Nothing was rendered for ink, and nothing here shows writing.

## Credit

CT data: Vesuvius Challenge open data, CC BY-NC 4.0. The file forms and the idea of matching blocks by phase correlation follow the project's [volume registration](https://github.com/ScrollPrize/villa/tree/main/foundation/volume-registration) (MIT); packed volumes are read with [vc-delta3d](https://github.com/ScrollPrize/vc-delta3d) (MIT). Our code: MIT.
