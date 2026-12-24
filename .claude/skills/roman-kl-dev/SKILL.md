---
name: roman-kl-dev
description: >-
  Use for any work in Cocoa/projects/roman_kl: likelihoods, yamls, notebooks,
  tests, scripts, READMEs, emulators and FoM checks. Roman kinematic-lensing
  cosmic shear forecast.
---

# Roman KL (roman_kl)

Synthetic Roman kinematic-lensing (KL) forecast. The flagship example is KL
cosmic shear in Fourier band powers: 20 band powers for each of the 55
source-bin pairs, with the mask keeping 1,100 entries
(`EXAMPLE_EVALUATE1.ipynb`); the galaxy combos read
`roman_kl_3x2.dataset`. The [README](../../../README.md) covers running the
project, baryonic feedback, hybrid emulators, tests, covariances and
notebooks.

## Files an agent needs

- likelihood/: `_cosmolike_prototype_base.py` plus five combos
  (`cosmic_shear`, `combo_2x2pt`, `combo_3x2pt`, `combo_xi_gg`,
  `combo_xi_ggl`), each a .py + .yaml pair, with `params_lens.yaml` and
  `params_source.yaml`. The yaml headers document every accuracy key with its
  measured convergence.
- EXAMPLE files at the project root: `EXAMPLE_EVALUATE1-3.yaml` (1 with a
  notebook), `EXAMPLE_EVALUATE_COVARIANCE.*` and the hybrid evaluates
  `EXAMPLE_EMUL2_EVALUATE1-3.yaml`; configuration 3 is configuration 2 with
  w0waCDM dark energy sampled. The samplers live in subfolders: mcmc/
  (`EXAMPLE_MCMC1-3.yaml`, `EXAMPLE_EMUL2_MCMC1-3.yaml`,
  `EXAMPLE_EMUL2_NAUTILUS1-3.py`), min/ (`EXAMPLE_EMUL2_MINIMIZE1-3.py`),
  prof/ (`EXAMPLE_EMUL2_PROFILE1-3.py`) and post/ (`EXAMPLE_POST1-3.yaml`,
  the CAMB reweighting every EMUL2 chain needs before constraints are
  quoted).
- interface/: `interface.cpp`, the compiled stub
  `cosmolike_roman_kl_interface.py` and one wrappers module
  `cosmolike_roman_kl_notebook_wrappers.py` — never a third wrapper file.
- [tests/README.md](../../../tests/README.md) routes the sectors: data_vector/
  (reads only the pinned `frozen/` snapshot plus `manifest_sha256.json`),
  covariance/ (needs the covariance build), the optional studies/, and a
  matter-spectrum emulator comparison against CAMB over the cosmological
  prior. Run sectors in separate Python invocations, one project at a time.
- [covariance/README.md](../../../covariance/README.md) and
  `covariance/compute_covariance.py` build the forecast covariance.

## Differences from lsst_y1, with their reasons

- Kinematic-lensing band powers: shear is measured from galaxy kinematics and
  binned in Fourier band powers instead of real-space $\xi_\pm$.
- For examples with galaxy clustering, keep SVD rank 2 and its cap of
  4000. The 20 retained clustering band centers extend to 3503.76.
  Galaxy–shear keeps FKEM with cap 225. Joint sampling uses radial boost
  4 (2045 nodes); joint chain reweighting uses boost 8 (4089 nodes).
  Compare predictions with SVD rank 16 and boost 16 using the full survey
  precision on 25 broad and 25 joint Fisher-focused draws before changing
  these settings. See [the non-Limber checks](../../../tests/data_vector/README.md#nonlimber_checks).
- The source and lens table `Roman_tomo_Ntomo10_src.nz` has 1,000 rows
  from z = 0 to 3. The last positive entry at z = 2.5526 sets the upper
  support used by the core. A tiny negative tail ends at z = 2.6156.
  All entries from z = 2.6186 onward are zero. The radial grid extends
  to `nonlimber_zmax: 4.5`.
- The kinematic lensing model uses each galaxy's measured orientation.
  Its shear estimate therefore omits intrinsic alignment, and
  `likelihood/params_source.yaml` fixes the alignment amplitudes to zero.
- The frozen test snapshot assumes CAMB with the halofit tolerance patch
  (bisection stop at 1e-7 instead of 1e-3): on stock CAMB the 3x2pt and
  2x2pt references move by delta chi2 = 0.76 and 0.75 (measured 2026-11-04),
  beyond the 0.2 band (tests/README.md warning).

## Shared guidance

- Emulator accuracy and cheap FoM tests follow Cocoa's
  [emulator accuracy and cheap FoM guidance](../../../../../../.claude/skills/cocoa-maintenance/SKILL.md#emulator-accuracy-and-cheap-fom-tests-keep-their-purposes-separate);
  the benchmark and FoM recipes live only there.
- For ordinary MCMC, evaluate, Nautilus, minimization and profiles, save
  25 focused and 25 broad draws per configuration. Vary cosmology and nuisance
  parameters together, reuse fixed-seed points and keep known failures as
  separate checks. Use posterior or Fisher draws for the focus. Keep every
  point, focused or broad, inside the emulator-friendly region (Cocoa
  maintenance skill, section "The emulator-friendly region for tests").
  Require $\Delta\chi^2<0.2$ there with the full retained covariance. Broad
  misses guide postprocessing. Broad-prior failures, however many, do not by
  themselves justify higher ordinary defaults. Select by golden rule 1 of the
  Cocoa maintenance skill (fixed scripted order, local controls first, 10%
  rule on committed times); timings taken during a run never select.
  Timings are descriptive across machines; apply YAML changes explicitly.
  Start the Fisher screen at those ordinary controls with the same cap and
  all active non-Limber early exits disabled (Cocoa maintenance golden
  rule 2). Use a short global High/Higher/Highest ladder and the
  approximate FoM from selected refined derivatives only.
- Check every change against the
  [golden rules](../../../../../../.claude/skills/cocoa-maintenance/SKILL.md#golden-rules-check-every-change-against-these).
- Before any expensive test run (FoM ladder, Fisher reference, E5, N-models,
  refreeze), check every configuration it reads twice against the current
  standard (golden rule 13): HMCode2020, N_eff 3.046, each example's pinned
  CAMB set,
  MCMC accuracy for route comparisons, Fisher settings only for derivatives.
- C, interface and performance work follows the core
  [cosmolike-dev skill](../../../../../external_modules/code/cosmolike_core/.claude/skills/cosmolike-dev/SKILL.md).

## LaTeX notes: check every build

Before installing a note's PDF (`notes/<note>/`), check the build:
- The log has no errors and no undefined references or citations, and
  it reports `Output written on <note>.pdf (N pages ...)`.
- The PDF text has no `??`. This command prints nothing:
  `gs -q -dNOPAUSE -dBATCH -sDEVICE=txtwrite -o - <note>.pdf | grep -n '??'`
  (`pdftotext <note>.pdf -` works too where poppler is installed).
- Render every page and look at them:
  `gs -q -dNOPAUSE -dBATCH -sDEVICE=png16m -r60 -o page-%03d.png <note>.pdf`.
  No page holds only a figure and white space, and each float sits near
  its first reference.
- The file starts with `%PDF` and ends with `%%EOF`; a build cut short
  leaves a truncated PDF.
