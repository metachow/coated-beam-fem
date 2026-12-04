# coated-beam-fem

Finite element model of a coated cantilever (bilayer beam) chemical sensor that couples
Fickian through-thickness diffusion in the coating, standard-linear-solid viscoelastic
relaxation, and beam bending. The code reproduces every figure and table of

> Y.C. Zhou, K. Minami, G. Yoshikawa,
> *Through-thickness diffusion and viscoelastic relaxation in coated-beam chemical sensors*,
> Materials Today Communications 58 (2027) 116798.
> <https://doi.org/10.1016/j.mtcomm.2026.116798>

The model is a reduced 1D formulation: Hermite beam elements along the length, linear
diffusion elements through the coating thickness, an exponential SLS update, and a
staggered Newmark scheme (Algorithm 1 of the paper). It runs in seconds to minutes on a laptop.

<p align="center">
  <img src="docs/transient_verification.png" width="560"
       alt="Normalized curvature versus time for six diffusion-to-relaxation ratios: FEM markers on Yang's analytical curves">
</p>

The FEM reproduces the analytical transient of Yang (2017) over three decades of the
diffusion-to-relaxation ratio, from a pronounced overshoot (fast diffusion) to a monotonic rise
(slow diffusion). Fig. 3 of the paper, `figures/paper_figures.py`.

## Model

<p align="center">
  <img src="docs/mesh_schematic.png" width="820"
       alt="Mesh schematic: Hermite beam elements along the cantilever and linear diffusion elements through the coating">
</p>

Hermite beam elements carry the bending (nodes on the neutral axis, two Gauss points per element
in the coating), and a column of linear elements resolves diffusion through the coating thickness
with C = C_s at the free surface. Fig. 1 of the paper, `figures/paper_figures.py`.

## Main result

<p align="center">
  <img src="docs/overshoot_map.png" width="820"
       alt="Overshoot ratio maps over diffusion-to-relaxation ratio, thickness ratio and modulus ratio">
</p>

Overshoot ratio of the curvature transient (a) in the thin-film limit and (b) for a finite
coating, with the overshoot threshold m_os and the static optimum m_opt. Fig. 7 of the paper,
`figures/fig_overshoot_map.py`.

These images use the metachow plotting style of this repository; the article prints the same
data in a different style (see [Figure style](#figure-style)).

## Requirements

Python 3.10 or newer with NumPy (2.0 or newer), SciPy and Matplotlib:

```
pip install -r requirements.txt
```

Tested with Python 3.13, NumPy 2.3.5, SciPy 1.16.3 and Matplotlib 3.10.6, and with NumPy 2.5
and Matplotlib 3.11.

### Figure style

The figures here use the metachow plotting style (`figures/metachow.py`,
`figures/metachow.mplstyle`), so colours, fonts and legends differ from the versions printed in
the article. The plotted data are the same. Text is set in Inter if it is installed (otherwise
Arial or DejaVu Sans) with STIX math. `pip install colorspacious` is optional and only refines
the colour ramps.

The COMSOL cross-check (`comsol/`) additionally needs COMSOL Multiphysics 6.1 with the
Structural Mechanics Module. Its results are included in `data/comsol_out/`, so COMSOL is
not needed to reproduce the figures.

## Quick start

```
python fem/verification.py          # component and coupling checks, exit code 0 if all pass
python figures/paper_figures.py     # Figs. 1-3, 5, 6, 8, A.9-A.11
python figures/fig_comsol_xcheck.py # Fig. 4
python figures/fig_overshoot_map.py # Fig. 7
python figures/fig_static_dynamic.py # Fig. C.12
```

Figures are written to `figures/output/` as PDF and PNG.

## Repository layout

```
fem/        solver: mesh, material, elements, assembly, time integration,
            analytical reference solutions, surface boundary conditions, verification
figures/    one script per published figure (paper_figures.py holds the shared style)
analysis/   convergence study, root-found overshoot thresholds, axial-balance checks,
            uniform-uptake comparison, COMSOL comparison
comsol/     COMSOL 6.1 Java class for the 2D plane-stress cross-check and its batch script
data/       cached results read by the figure scripts
```

## Figures

| Paper | Script | Function / notes |
|---|---|---|
| Fig. 1 | `figures/paper_figures.py` | `fig_mesh_schematic` |
| Fig. 2 | `figures/paper_figures.py` | `fig4_static_coupling` |
| Fig. 3 | `figures/paper_figures.py` | `fig5_transient_coupling` |
| Fig. 4 | `figures/fig_comsol_xcheck.py` | reads `data/comsol_out/`, `data/beam_m*.csv` |
| Fig. 5 | `figures/paper_figures.py` | `fig18_thickness_crossover` |
| Fig. 6 | `figures/paper_figures.py` | `fig19_transient_shape` |
| Fig. 7 | `figures/fig_overshoot_map.py` | reads `data/overshoot_map_data_v3.npz`, `data/threshold_rootfind.npz` |
| Fig. 8 | `figures/paper_figures.py` | `fig_bc_overshoot` |
| Fig. A.9 | `figures/paper_figures.py` | `fig1_natural_freq` |
| Fig. A.10 | `figures/paper_figures.py` | `fig2_sls_creep` |
| Fig. A.11 | `figures/paper_figures.py` | `fig3_diffusion_profiles` |
| Fig. C.12 | `figures/fig_static_dynamic.py` | reads `data/beam_m0p5.csv` |

The function names are internal names from the development history. Output files are
named by paper figure number (for example `Fig07_overshoot_map.pdf`).

## Tables and other results

| Paper | Script |
|---|---|
| Table 4 (convergence) | `analysis/convergence_study.py` |
| Table 5 (uniform uptake) | `analysis/uniform_uptake_compare.py` |
| Table B.7 (axial balance) | `analysis/axial_check.py` |
| Table B.8 (axial balance over Fig. 7b) | `analysis/axial_map_check.py` |
| Overshoot thresholds in Fig. 7(b) | `analysis/threshold_rootfind.py` |
| Fig. 4 beam curves, COMSOL comparison, timing | `analysis/beam_xcheck.py`, `analysis/compare_comsol.py`, `analysis/time_beam_cases.py` |

Run them from the repository root, for example `python analysis/convergence_study.py`.
Results go to `data/`. The map and root-finding scripts use all CPU cores and take up to
about an hour; the others finish in minutes.

## Data

`data/` holds results that are slow to recompute:

- `overshoot_map_data_v3.npz`: FEM sweep behind Fig. 7(b). Delete it and run
  `figures/fig_overshoot_map.py` to recompute.
- `threshold_rootfind.npz`/`.txt`, `axial_map_check.csv`, `axial_map_check_summary.txt`,
  `axial_check_results.csv`, `uniform_uptake_results.csv`, `convergence_results.csv`:
  outputs of the corresponding `analysis/` scripts, behind Tables 4, 5, B.7 and B.8.
- `beam_m0p5.csv`, `beam_m2p0.csv`, `beam_m5p0.csv`: beam FE curvature for the COMSOL cases.
- `comsol_out/*_kappa.txt`: COMSOL 6.1 results (time, normalized curvature, uptake) for
  m = 0.5, 2, 5 and a refined mesh at m = 2.

## Citation

If you use this code, please cite the article above. A `CITATION.cff` file is included.

## License

MIT, see `LICENSE`.
