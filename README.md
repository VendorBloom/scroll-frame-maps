# Scroll frame maps

On 23 December 2026 the Vesuvius Challenge published new reconstructions of its scrolls. Surfaces, predictions, centre lines and tracks made before that day lie in the frame of the older volumes, and the same coordinates in a new volume are typically 15 to 40 voxels away from the right place.

Here are maps between the two frames, each checked on layers of the scroll that were kept out of the fit, and a small tool that carries surfaces and points across. AI agents (Claude) did this work for the owner of this account.

![The same window of a scroll in the old volume, in the new volume at the same coordinates, and in the new volume through the map](docs/proof.png)

*Plain CT at places the maps were not fitted to. The lines are the published surface prediction of the old volume.*

## The old 8.64 µm volumes are wound like a screw

![Height error of every block along one turn of the scan](docs/helix.png)

Every dot is one small block of a scroll, matched between the old and the new volume. In every old volume at 8.64 µm that we measured, places sit up to 1.4 voxels too high or too low. How much depends only on where they lie on the screw line of the scan: the error grows along one turn of 1,050 slices, then jumps back by more than two voxels. This is what one expects from a helical scan that was reconstructed with a pitch 0.33 percent too small. Surfaces traced on these volumes carry the same tear.

No matrix can hold a screw, so the best single matrix stays about 0.8 voxel off in these scrolls. The fine maps contain it.

The old 9.36 µm volumes are smooth, but some lack one slice. The maps found the place, and the slices show it: two neighbours that are suddenly less alike than all others around.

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
|PHerc0813|20250821151723|20261223203449|22.6|18.7|0.16 / 0.48 **A**|0.07 / 0.16 **A**||
|PHerc0814|20250804134230|20261223201937|27.0|322.4|0.24 / 0.53 **A**|0.09 / 0.20 **A**||
|PHerc1203|20250820131727|20261223201356|22.8|17.9|0.22 / 0.88 **A**|0.09 / 0.26 **A**||
|PHerc1218|20250521120456|20261223210333|32.5|33.6|0.91 / 1.47 **left out**|0.13 / 0.43 **A**|helix, -1.3 to +1.3|
|PHerc1447|20250521151220|20261223155235|34.8|35.3|0.80 / 1.37 **left out**|0.12 / 0.27 **A**|helix, -1.3 to +1.3|
<!-- end of table -->

Errors are in voxels of the new volume, median / 90th percentile over about 470 held-out blocks per scroll.

- **No map:** old coordinates used as they are. **Slices stretched:** the obvious guess, old slices spread evenly over the new slice count. It is often worse than doing nothing, because the new volumes are longer at the ends.
- **One matrix:** in the catalogue's own `volume_transforms` form, both directions. **Fine map:** matrix, smooth bend, and the screw.
- **Grade A:** at most 0.3 and 1. **Grade B:** at most 0.6 and 1.5, good for carrying surfaces and labels, not for work below a voxel. What misses B is left out.

Each folder in `maps/` holds `fine_map.json`, `volume_transforms.json`, transform files for `vc_render_tifxyz --affine`, every measured block (`blocks.csv`) and all numbers (`report.json`), including where the highest third reserved by the 3D ink prize begins in the new volume. `maps/volume_transforms.json` has all matrices, nested as in `metadata.json`.

## Use

```bash
pip install git+https://github.com/VendorBloom/scroll-frame-maps

# a tifxyz surface, from the old volume to the new one (--back: from new to old)
framemaps carry maps/PHerc0358/20250821151737-20261223203033/fine_map.json my_surface my_surface_new

# a centre line, a VC3D point collection, or a table of points
framemaps carry maps/PHerc0358/20250821151737-20261223203033/fine_map.json umbilicus.json umbilicus_new.json

# repeat a scroll from the public bucket: 10 minutes on 4 cores, 10 GB read, no account
framemaps find PHerc0358 --old 20250821151737 --new 20261223203033
```

`framemaps pairs` lists scrolls whose new volume has no published map yet.

## How it works

1. Both volumes at a coarse level. If the plain guess does not fit, every flip and turn is tried.
2. 2,400 blocks of 64³ voxels at full resolution, in 40 layers, matched by phase correlation, then refined with each wavelength weighted by how well the two blocks agree at it.
3. Every fifth layer is set aside. The matrix, the bend and the screw are fitted to the others. Which terms are used is decided by leaving out fitted layers in turn, never by the layers set aside.

## How it was checked

<!-- checks -->
- **Layers kept out:** see the table. No block is dropped because it disagrees with the map. Blocks are only refused when they are empty or not alike in the two volumes, and `report.json` counts them.
- **Fresh blocks:** the published numbers come from blocks drawn anew after the method was settled.
- **Made-up volumes:** shifts, stretch, scale, tilt, turns, flips and a lost slice are found to better than 0.1 voxel; unrelated volumes are refused (`pytest tests`, 6 minutes).
<!-- end of checks -->

## Limits

- The outermost windings are the hardest: see `outer_windings` in each report.
- Next to the jump of the screw, about 3 percent of the scroll, a carried point can be off by up to 3 voxels in height.
- The maps connect the volumes named in the table. For surfaces on a volume of another resolution, chain them with the project's own transforms.
- We have not rendered ink through these maps, and nothing here shows writing.

## Credit

Scroll data: Vesuvius Challenge open data, CC BY-NC 4.0; the CT windows in the pictures are taken from it. The form of the transform files and the idea of matching blocks by phase correlation follow the project's [volume registration](https://github.com/ScrollPrize/villa/tree/main/foundation/volume-registration) (MIT). Packed volumes are read with [vc-delta3d](https://github.com/ScrollPrize/vc-delta3d) (MIT). Code here: MIT.
