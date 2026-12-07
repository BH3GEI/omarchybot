# Generated scenes (World Labs Atlas API)

Scripts used to turn one reference image of a tabletop lab into posed views, a refined Gaussian splat and a collision mesh,
as candidate background/clutter for twin generalisation tests.

- `wl.py`: minimal API client (key from `WLT_API_KEY`).
- `cams.py`: camera poses for the multi-view generation.
- `run_lab.py`: refine splats → mesh with collider boxes; writes into `../out/`.
