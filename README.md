# Stitch

Mac-native drop target for planar-stitching overlapping flatbed TIFF scans (CD booklets / multipanel digipaks). Overlap-strip registration (phase + ECC), optional rigid Euclidean refine for small re-seat rotations, light gain balance, narrow mid-overlap feather. Two-panel drops auto-detect left/right vs top/bottom. For 3+ panels (e.g. 2×2 grids when artwork is larger than the glass), discovers horizontal and vertical adjacencies, locks each row rigidly then stacks rows, and composes with mid-overlap ownership. No perspective / panorama skew.

Same layout as [descreen](../descreen): Python **engine** + AppKit **app**.

## Layout

- `engine/` — `stitch.py` CLI (`--json` for the app)
- `app/Stitch/` — Mac app (drop / Open two or more TIFFs)
- `scripts/sync-engine.sh` — venv + copy into app Resources
- `scripts/build-app.sh` — build `app/build/Stitch.app`

## Quick start

Requires Homebrew Python 3 (`brew install python`) and Apple Command Line Tools (or Xcode).

```bash
./scripts/sync-engine.sh
./scripts/build-app.sh
open app/build/Stitch.app
```

`build-app.sh` always re-runs `sync-engine.sh` so the app does not keep a stale
`Resources/engine`.

Engine only:

```bash
cd engine && ./setup.sh
./stitch-engine panel_a.tif panel_b.tif panel_c.tif
./stitch-engine --json -o out.tif *.tif
```

Inputs are sorted by filename unless you pass `--keep-order`. Output defaults to `<first>-stitched.tif`.

Default pipeline: predicted overlap strips → phase correlation + ECC → rigid strip refine when a small rotation helps → 1D piecewise seam remap → gain + soft feather. Two inputs probe left/right and top/bottom at 0.25× and keep the stronger lock. Three or more inputs use H/V strip locks; 2×2 grids discover topology at 0.25× (parallel), then stitch each row rigidly and rigidly stack the rows. Pass `--legacy-opencv-stitcher` only for A/B against the old `cv.detail` path. No straighten / crop / autocomplete UI.

## License

Personal tooling. Algorithm lives in `engine/stitch.py`.
