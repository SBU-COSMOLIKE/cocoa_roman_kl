# Data-vector and likelihood tests

The frozen snapshot `frozen/` and its manifest `manifest_sha256.json`
live in the parent `tests/` directory.

These tests check that the Roman kinematic-lensing likelihood (cosmic shear, galaxy–shear and
galaxy clustering as Fourier band powers) reads its inputs
correctly, that parameter and setting changes update the predictions,
and that the numerical settings are accurate enough for the data
vector. Separate comparisons test the hybrid emulated pipelines (EMUL2)
against CAMB; no Roman KL example combines EMUL2 with Planck, so this
project has no CMB-spectrum comparison.

Numerical accuracy is measured by the prediction difference:

```math
\Delta\chi^2 = \delta d^{\mathsf T} C^{-1} \delta d .
```

Here $`\delta d`$ is the tested prediction minus the reference
prediction on the retained data rows, and $`C`$ is the measurement
covariance. A numerical setting passes when $`\Delta\chi^2 < 0.2`$ at
every tested point.

The frozen-reference checks also catch a race condition: a bug where
evaluating several points in a row corrupts a later result through
leftover internal state or colliding OpenMP threads. The accuracy checks
of `test_accuracy.py`, the E1–E4 emulator checks and the E5
hybrid-emulator comparison are advisory: they report their distances
without a pass limit. Every other check asserts its stated condition.

The mechanism of every shared check family is documented once in
[the shared data-vector checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_checks)
of the CosmoLike core. This file records what Roman KL runs and what it
measured.

# Table of contents

1. [Running the tests](#run_tests)
    1. [HPC core suite and MPI accuracy campaign](#hpc_mpi_accuracy)
2. [The tests](#the_tests)
    1. [CAMB settings of the checks](#camb_baseline)
    2. [The CFASTPT vs FASTPT comparison](#cfastpt_fastpt)
        1. [Accuracy of the FAST-PT grids](#fastpt_minimum)
    3. [HMCode2020 and EuclidEmulator2](#halofit_ee2)
    4. [The EE2 modification tests](#ee2_tests)
    5. [Frozen emulator checks](#advisory_checks)
    6. [Scale-cut diagnostics](#scale_cut_diagnostics)
    7. [Native integration accuracy](#native_integration_accuracy)
        1. [Cosmologies and nuisance parameters](#native_integration_points)
        2. [Broad-prior stress points](#native_integration_selection)
        3. [Shear refinement for postprocessing](#native_integration_results)
        4. [Running the native integration check](#native_integration_running)
    8. [Accuracy checks](#accuracy_checks)
        1. [Complete-model cost diagnostic](#accuracy_cost)
    9. [The N-random-models check](#nmodels_check)
        1. [Running the N-random-models check](#nmodels_running)
        2. [How the points are drawn](#nmodels_draw)
        3. [The N-random-models figure](#nmodels_figure)
        4. [Measured N-random-models results](#nmodels_results)
    10. [Baryonic feedback checks](#baryon_checks)
    11. [The photo-z convention checks](#photoz_conventions)
        1. [Redshift-table state](#nz_cache_roundtrip)
    12. [The non-Limber checks](#nonlimber_checks)
        1. [Clustering settings for sampling and reweighting](#nonlimber_kl_settings)
        2. [Reweighting a Roman KL joint chain](#nonlimber_kl_reweighting)
    13. [The sector-ladder cache check](#cache_ladder)
    14. [Setting sequences](#setting_sequences)
    15. [The non-Limber early-exit tolerance checks](#nonlimber_tolerance)
3. [Hybrid-emulator accuracy test](#hybrid-emulator-accuracy-test)
    1. [Analysis and emulator bounds](#emulator_training_range)
    2. [Saved comparison figures](#emulator_figures)
    3. [Benchmarks and the physics guard](#emulator_benchmarks)
    4. [Running the comparison](#emulator_running)
    5. [Plot a saved comparison](#emulator_plot)
    6. [Regenerating the saved reference](#fisher_reference_regeneration)
4. [FoM convergence](#fom-convergence)
    1. [Reading the FoM changes along the ladder](#fom_ladder_results)
    2. [What the FoM measures](#fom_definition)
    3. [Why one full Fisher calculation is enough for this estimate](#fom_noise_model)
    4. [Quick screen](#fom_quick_screen)
    5. [Running the FoM checks](#fom_running)
5. [Appendix](#appendix)
    1. [FAQ: What does this project's snapshot hold?](#frozen_copy)
    2. [FAQ: How can maintainers refresh the snapshot?](#refreeze)

## Running the tests <a name="run_tests"></a>

Use Bash in the main `cocoa/Cocoa/` directory with the Cocoa Conda
environment activated.

**Step 1:** Load Cocoa.

```bash
source start_cocoa.sh
```

**Step 2:** Set four OpenMP threads and one BLAS thread.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step 3:** Run the data-vector tests.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector
```

With four threads, pytest skips the [eight-thread integration timing
comparison](#native_integration_running). The standalone commands below use
this same setup unless they specify another thread count. Pytest's `-s` displays
the diagnostics printed by a check and `-v` identifies each test and its
status. For a subprocess check, the parent verifies the expected exit
status and assertions; a native error message by itself proves nothing.

To run only the unittest classes, use discovery below. Use pytest above to
include standalone and parameterized tests.

```bash
python -m unittest discover -s projects/roman_kl/tests/data_vector -v
```

### HPC core suite and MPI accuracy campaign <a name="hpc_mpi_accuracy"></a>

From the `Cocoa/` directory after `source start_cocoa.sh`, submit one job:

```bash
sbatch projects/roman_kl/tests/data_vector/run_uofa.sbatch
```

The [SLURM script](run_uofa.sbatch) is an example adjusted to UofA and requests an exclusive 96-core node.
It runs the ordinary data-vector pytest suite at four OpenMP threads,
excluding the duplicate native integration class. It then runs the native
scan at 12 MPI ranks × 8 threads, the timed cost grid at 12 ranks × 4
threads, and refinement at 2 ranks × 4 threads. Every rank uses one BLAS
thread. The 12-rank cost grid uses 48 of the allocated cores; this is a
conservative placement pending a UofA binding check. The same job's saved
native selection is used in the refined comparison. Results go to fresh
`projects/roman_kl/chains/mpi_accuracy/$SLURM_JOB_ID/` leaves. The
`core_suite.rc`, `cost_base/complete.rc` and `cost_refined/complete.rc`
files mark completed stages; the SLURM log name also contains the job ID.
An advisory project lock prevents concurrent submissions of this script;
ordinary pytest may write project-default files. Do not overlap a manual
pytest run with this job.

The script redraws the native figure from `$run_dir/native` and gives
refinement `$run_dir/native/native_integration_selection.txt`. To
redraw after the job, replace `JOB_ID` with the ID printed by `sbatch`.

**Step 1:** Redraw the native integration figure:

```bash
python projects/roman_kl/tests/data_vector/test_accuracy.py --redraw-native projects/roman_kl/chains/mpi_accuracy/JOB_ID/native
```

**Step 2:** Redraw the refined cost figure:

```bash
python projects/roman_kl/tests/data_vector/test_accuracy.py diagnose --replot projects/roman_kl/chains/mpi_accuracy/JOB_ID/cost_refined
```

Pass your site's account or partition with `sbatch` options if required;
no personal allocation is hardcoded. Under one hour on a 96-core node is
an unmeasured target, and the job requests four hours of scheduler time.

The job also runs standard FoM screens and bounded Fisher contour
calibrations for shear and 3×2pt. These use separate fresh outputs because
the standard FoM and contour benchmark can have different fiducials.
Shear uses seven MPI ranks, 3×2pt uses five, and each rank uses four
OpenMP threads; these placements are UofA examples, not measured scaling
results. The job redraws the refined cost figure from its saved record.

The E5 emulator comparison and standalone N-model regeneration remain
separate; use the commands under [E5](#emulator_running) and
[N-model plots](#nmodels_figure). This script does not execute every
standalone diagnostic in this guide.

## The tests <a name="the_tests"></a>

The frozen examples cover cosmic shear, galaxy clustering and galaxy–shear
correlations. The ten source bins give 55 shear pairs. Each pair has 20 band
powers; the shear example has 1,100 entries. The full example adds 45 galaxy–shear
and ten clustering pairs, for 2,200 entries.

The standard configurations get four tests each - the frozen-reference
drift check and the race check, in NLA and in TATT
([mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen)).
The TATT variants set

    IA_model: 1
    ROMAN_KL_A2_1: 0.05
    ROMAN_KL_BTA_1: 0.05
    ROMAN_KL_A2_2: -1.51541

The frozen data and reference values feed the regression and numerical checks:

```mermaid
flowchart TD
  A["generate_frozen_reference.py"] --> B["frozen/: configurations, data, reference fit chi-squared"]
  B --> C["Regression: frozen fit and repeatability"]
  B --> D["Numerical: accuracy, power-model and emulator comparisons"]
```

The test modules group related calculations. This project's configurations and test numbers:

| file | data | configuration | tests |
|---|---|---|---|
| `test_examples.py` | Roman KL | cosmic shear | 1-4 |
| `test_examples.py` | Roman KL | 3x2pt | 5-8 |
| `test_examples.py` | Roman KL | 2x2pt | 11-14 |
| `test_matter_power.py` | Roman KL | CFASTPT versus FASTPT sweep | 15-17 |
| `test_matter_power.py` | Roman KL | EE2 race | 18 |

The table below says what each file does.

| File | What it does |
| --- | --- |
| [test_examples.py](test_examples.py) | Evaluate the frozen cosmic-shear, 3x2pt and 2x2pt configurations and compare $`\chi^2`$ with the frozen references; repeat the fiducial after other points (race check). |
| [test_accuracy.py](test_accuracy.py) | Compare the default numerical settings with refined settings and score each difference with $`\Delta\chi^2`$; check the accepted range of `integration_accuracy`. |
| [test_matter_power.py](test_matter_power.py) | Compare the C and Python perturbation (FAST-PT) calculations. |
| [test_matter_power.py](test_matter_power.py) | Compare HMCode2020 with EuclidEmulator2 and repeat the EE2 fiducial after other points (race check). |
| [test_matter_power.py](test_matter_power.py) | Compare the baryonic-feedback routes with refined settings and with their frozen predictions. |
| [test_nonlimber.py](test_nonlimber.py) | Split the shear and galaxy–shear spectra at a wavenumber cut and check the retained multipole bands. |
| [test_nonlimber.py](test_nonlimber.py) | Change the angular projection of galaxy–galaxy lensing and measure the prediction difference. |
| [test_nonlimber.py](test_nonlimber.py) | Change the angular projection of galaxy clustering and measure the prediction difference. |
| [test_nonlimber.py](test_nonlimber.py) | Change the non-Limber early-exit tolerance and compare predictions and derivative noise. |
| [test_nonlimber_endpoint.py](test_nonlimber_endpoint.py) | Move the end of the non-Limber radial grid and compare with a fresh process. |
| [test_photoz_conventions.py](test_photoz_conventions.py) | Change the interpolation or the z-column reading of the redshift distributions and measure the prediction difference. |
| [test_nz_cache_roundtrip.py](test_nz_cache_roundtrip.py) | Change how the redshift tables are read and reconstructed; check that restoring the settings restores every value. |
| [test_cache_consistency.py](test_cache_consistency.py) | Walk the sector ladder forward and in reverse and require the same final vector. |
| [test_cache_consistency.py](test_cache_consistency.py) | Change initialized native settings and compare with a fresh process at the same settings. |
| [test_emul2.py](test_emul2.py) | Check the EMUL2 providers of the examples and run the E1–E5 emulator comparisons. |

Input and state-update checks catch implementation errors. Numerical
convergence checks establish whether a calculation meets the
$`\Delta\chi^2 < 0.2`$ target. Comparisons between different physical
models (HMCode2020 against EuclidEmulator2, for example) report their
differences; they do not require those models to agree within the
numerical tolerance.


Run the twelve frozen regressions for cosmic shear, 2×2pt and 3×2pt:

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_examples.py
```

Read the frozen and current fit χ² at the same parameters (allowed drift
0.2), then the fresh and tenth evaluation of that point (allowed drift
$10^{-4}$). A failure in the latter suggests dependence on evaluation
order.

### CAMB settings of the checks <a name="camb_baseline"></a>

The frozen configurations, the fiducial accuracy checks, the N-random-models
check, the hybrid-emulator benchmark and the default tier of the FoM
convergence check all use the CAMB settings of the examples
(`EXAMPLE_EVALUATE1.yaml` for cosmic shear, `EXAMPLE_EVALUATE2.yaml`
for 3x2pt). The high-accuracy side of the accuracy and N-random-models
checks raises them to `AccuracyBoost` 2, `k_per_logint` 50 and `kmax`
50 Mpc⁻¹. The pushed likelihood requests power to
`accuracyboost × kmax_boltzmann` = 3 × 40 = 120 Mpc⁻¹, which sets the
effective CAMB transfer cutoff.

| Setting | MCMC setting |
| --- | ---: |
| `halofit_version` | `mead2020` |
| `AccuracyBoost` | 1.05 |
| `k_per_logint` | 10 |
| `kmax` (Mpc⁻¹) | 10 |
| `lens_potential_accuracy` | 1 |
| `nnu` | 3.046 |
| `standard_neutrino_neff` | 3.046 |
| `num_massive_neutrinos` | 1 |
| `mnu` (eV) | 0.06 |

The shear class uses integration level 0 and radial multiplier 1. The galaxy
joint examples override the class with level 1 and radial multiplier 4. Galaxy
clustering uses SVD rank 2 to cap 4000. Galaxy–shear uses FKEM to cap 225.
The radial integrals extend to redshift 4.5.
[Shear settings](../../EXAMPLE_EVALUATE1.yaml) · [Joint settings](../../EXAMPLE_EVALUATE2.yaml)

### The CFASTPT vs FASTPT comparison <a name="cfastpt_fastpt"></a>

The sweep mechanism, the zero-baseline construction and the
`--high`/`--mask` options are in
[the shared checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_fastpt).
Here, test 15 runs it on cosmic shear, test 16 on the 3x2pt likelihood
and test 17 on the 2x2pt likelihood. In test 16 the frozen
configuration fixes the one-loop bias amplitudes (`ROMAN_KL_B2_*`) at
zero, so the sweep scores the intrinsic-alignment tables alone on the
wider data vector; in test 17 the TATT tables are scored through
galaxy-galaxy lensing alone.

#### Accuracy of the FAST-PT grids <a name="fastpt_minimum"></a>

The recorded FFT comparison holds the projection settings fixed and
varies the TATT parameters at 30 common points. Each entry is the largest prediction
distance from CFASTPT over those points, with the frozen mask. The refined
calculation doubles both FAST-PT grid boosts, from 1 to 2.

| Probe | Default FAST-PT grids, max Δχ² | Refined FAST-PT grids, max Δχ² |
| --- | ---: | ---: |
| Cosmic shear | 0.19 | 0.18 |
| 3×2pt | 0.18 | 0.17 |
| 2×2pt | 1.2×10⁻⁵ | 1.1×10⁻⁵ |

[Saved 30-point distances at both CAMB and CosmoLike settings](figures/fastpt_grid_comparison.json)

![CFASTPT versus the default and refined FAST-PT grids at 30 TATT points, under the MCMC and raised numerical settings](figures/fastpt_grid_comparison.png)

Every recorded distance is below the 0.2 accuracy threshold. The
default cosmic-shear maximum is close to it at 0.194; raising CAMB
and CosmoLike settings lowers that maximum to 0.077, and refining the
FAST-PT grid lowers it further to 0.051. Values printed as zero are
shown at $`5\times10^{-7}`$ in the figure.

**Step 1:** Compare the two implementations at the default CAMB and CosmoLike settings.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_matter_power.py \
  -k "TestCfastptVsFastptSweep"
```

**Step 2:** Repeat the comparison with the higher accuracy settings.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_matter_power.py \
  -k "TestCfastptVsFastptSweep" --high=1
```

**Step 3:** Redraw the saved comparison.

```bash
python external_modules/code/cosmolike_core/shared_test_units/plot_fastpt_sweep.py \
  projects/roman_kl/tests/data_vector/figures/fastpt_grid_comparison.json \
  projects/roman_kl/tests/data_vector/figures/fastpt_grid_comparison.png
```

### HMCode2020 and EuclidEmulator2 <a name="halofit_ee2"></a>

**Mechanism.** NL1 predicts cosmic shear and NL2 predicts the full 3×2pt
data vector at ten common cosmologies. At each point, the same linear
CAMB power, intrinsic alignments, redshift distributions and scale cuts
enter three calculations of the nonlinear matter power.

| Nonlinear prescription | Matter power used in the prediction |
| --- | --- |
| EuclidEmulator2 (EE2) | Linear CAMB power times EE2's gravity-only boost at $`z<10`$. At $`z\geq10`$ the reference uses gravity-only HMCode2020. |
| HMCode2020 | CAMB with `halofit_version: mead2020` at every redshift. |
| HMCode2020 with feedback | CAMB with `halofit_version: mead2020_feedback` and $`\log_{10}(T_{\rm AGN}/{\rm K})=7.7`$. |

For either HMCode prediction, define $`\delta m=m_{\rm HMCode}-m_{\rm EE2}`$.
The squared distance $`\Delta\chi^2=\delta m^T C^{-1}\delta m`$ uses the
survey precision for the selected mask. The feedback comparison includes
both the change of gravity-only prescription and the response to feedback.
These are physical model differences. The checks require finite,
nonnegative distances and verify that activating feedback changes the
predicted data vector. The median and range below cover the ten
cosmologies with the frozen survey mask.

| Probe | Gravity-only HMCode2020, median (range) | HMCode2020 with feedback, median (range) |
| --- | ---: | ---: |
| Cosmic shear | 2×10² (3.3–5.1×10²) | 2.8×10³ (6.6×10²–4.4×10³) |
| 3×2pt | 8×10² (96–3.3×10³) | 8.2×10³ (2.8×10³–1.6×10⁴) |

![Distances from the EuclidEmulator2 prediction across ten cosmologies](figures/hmcode2020_vs_ee2.png)

[Cosmic shear values](figures/nonlinear_example1.txt) ·
[3×2pt values](figures/nonlinear_example2.txt)

**Step 1:** From the activated `Cocoa/` directory, run both probes with
the frozen survey mask.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_matter_power.py \
  -k TestHalofitVsEE2
```

The two files in `projects/roman_kl/chains/nonlinear_comparison/frozen/`
retain $`\Omega_m`$, $`n_s`$, $`10^9 A_s`$ and both distances for each
cosmology. The `--mask=ones` option repeats the check with every
data-vector element and writes a separate pair of tables under `ones/`.

**Step 2:** Redraw the prediction distances from the two saved tables.

```bash
python projects/roman_kl/tests/data_vector/test_matter_power.py \
  --redraw projects/roman_kl/tests/data_vector/figures
```

### The EE2 modification tests <a name="ee2_tests"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_ee2).
EE2 multiplies the linear matter power by a nonlinear boost. Cocoa reuses
the emulator and its trained coefficients across cosmologies. Its C++
implementation interpolates independent redshift, wavenumber and principal
component entries in parallel, with no shared mutable interpolation
accelerator. Bilinear interpolation replaces bicubic interpolation, so
agreement in the final shear prediction must be measured.
[C++ implementation](https://github.com/vivianmiranda/EuclidEmulator2/blob/77084311ef6ce94b44f731281b157be75260c8ad/src/emulator.cxx) ·
[Python interface](https://github.com/vivianmiranda/EuclidEmulator2/blob/77084311ef6ce94b44f731281b157be75260c8ad/src/euclidemu2.pyx)

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_matter_power.py::TestEE2Race
```

The check returns to the fiducial after nine other evaluations; fresh
and repeated fit χ² agree to eight printed decimals. The matched
comparison below prints the ten shear prediction distances to the
original EE2 build and their maximum (measured $`1.1\times10^{-4}`$,
limit 0.2).

Time just the boost returned to the likelihood on the same 111-redshift
by 1,500-wavenumber grid. Each implementation gets one warm-up followed
by ten changing cosmologies with one BLAS thread. The table gives the
change in mean boost time relative to the original serial implementation.
Negative values mean faster execution. CAMB and the survey projection
are outside this timer.

| EE2 implementation | OpenMP threads | Change in mean boost time |
| --- | ---: | ---: |
| Original | Serial | 0% |
| Cocoa | 1 | −86% |
| Cocoa | 4 | −93% |
| Cocoa | 8 | −94% |

Cocoa returned identical boost arrays across these thread counts.
The largest difference from the original boost was 0.58% on this grid.
The color below gives the separate shear prediction distance after
projection and application of the survey covariance.

![Ten shear comparisons against the original EE2 across matter density and primordial amplitude](figures/ee2_modifications/ee2_modifications.png)

**Repeat the matched comparison and timing** in a new directory:

```bash
python projects/roman_kl/tests/data_vector/test_matter_power.py \
  --ee2-benchmark /tmp/roman_kl_ee2
```

**Redraw without evaluating cosmologies** from that run's saved vectors
and timing record:

```bash
python projects/roman_kl/tests/data_vector/test_matter_power.py --redraw-ee2 /tmp/roman_kl_ee2
```

[Matched timing table](figures/ee2_modifications/ee2_speed.tsv) ·
[Measured grids and revisions](figures/ee2_modifications/ee2_timing.json) ·
[Shear vectors and precision](figures/ee2_modifications/ee2_predictions.npz)

### Frozen emulator checks (`test_emul2.py`, E1–E4) <a name="advisory_checks"></a>

At the frozen NLA fiducials, E1 and E3 compare the EMUL2 likelihood
score with its own recorded score for cosmic shear and 3×2pt,
respectively. E2 and E4 check whether returning to the same physical
point after nine intervening evaluations recovers the fresh-model score
with the configured OpenMP threads. Run all four checks from the
[activated environment](#run_tests):

```bash
python -m pytest -s -v \
  projects/roman_kl/tests/data_vector/test_emul2.py::TestEmul2Advisory
```

**Read a frozen-score result.** The shear check printed:

```text
  chi2 (this run)     = 0.127495
  frozen reference    = 0.127495
  |delta chi2|        = 0.000000   (limit: < 0.2)
  -> OK
```

The absolute score drift must be below 0.2. If it fails, compare the
frozen input and [reference score](../frozen/reference_chi2.json), the
installed emulator weights, and the likelihood settings before replacing
any reference.

**Read a repeatability result.** For the same shear model:

```text
  fresh-model chi2    = 0.12749476
  10th of 10 in a row = 0.12749476
  |delta chi2|        = 0.00000000   (consistent)
```

The fresh and returning scores must agree within $10^{-4}$. If they
do not, rerun the reported node with the same thread configuration and
inspect cached state across the intervening parameter changes. This is
a score comparison at one thread setting. [E5](#hybrid-emulator-accuracy-test)
answers a different question: it compares the **EMUL2 and CAMB
prediction vectors** at common cosmology and nuisance parameters using
the full survey precision.

**Check the configured providers.** Exercise the six actual EMUL2 Evaluate
and MCMC configurations, before and after requesting $`\sigma_8`$:

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_emul2.py -k test_emul2_runtime_providers
```

### Scale-cut diagnostics (`test_nonlimber.py`) <a name="scale_cut_diagnostics"></a>

**Which matter-power scales contribute to shear and galaxy–shear?**
Roman KL measures Fourier band powers. The UV-fraction cut splits each shear
or galaxy–shear spectrum at $`k_{\rm max}/D(z)`$, with $D(z)$ the linear growth
normalized at zero redshift, and projects both parts into multipole bands.
For each redshift pair it keeps consecutive low-multipole bands until the
high-wavenumber fraction reaches 5%. The fraction is
$`|C_{\rm UV}|/(|C_{\rm IR}|+|C_{\rm UV}|)`$. These diagnostics describe a
measurement's sensitivity; running them does not remove any survey bins.

**Run the four Fourier checks.**

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_nonlimber.py::TestSsGsScaleCut
```

- `test_shear`, `test_ggl_limber` and `test_ggl_fkem` check that the
  low- and high-wavenumber spectra add back to the unfiltered spectrum,
  that tighter cuts give nested selections and that the original data
  vector returns bit for bit.
- `test_shear_limber_reference` compares the low-wavenumber shear signal
  with an independent Limber integral.

**Plot the Fourier scale cuts.** Evaluate the three projected cut grids and
save the figure and its adjacent array files:

```bash
python projects/roman_kl/tests/data_vector/test_nonlimber.py \
  --plot-scale-cuts /tmp/roman_kl_fourier_cuts
```

To redraw from the published arrays without evaluating a model:

```bash
python projects/roman_kl/tests/data_vector/test_nonlimber.py \
  --redraw-scale-cuts projects/roman_kl/tests/data_vector/figures/fourier_scale_cuts
```

![Highest retained Fourier band across shear and galaxy–shear redshift pairs at each scale cut](figures/fourier_scale_cuts/fourier_scale_cuts.png)

Each step gives the highest retained center among 20 Fourier bands. Zero
means that no band survives. The line marks the median across redshift
pairs and shading spans their full range. The final $50\,h\,\mathrm{Mpc}^{-1}$
endpoint is tested separately and saved in the arrays. Both plotting
commands also write a PDF. [Shear grid](figures/fourier_scale_cuts/fourier_ss.npz) ·
[Galaxy–shear Limber grid](figures/fourier_scale_cuts/fourier_gs_limber.npz) ·
[Galaxy–shear FKEM grid](figures/fourier_scale_cuts/fourier_gs_fkem.npz).


### Native integration accuracy (`test_accuracy.py`) <a name="native_integration_accuracy"></a>

[**Mechanism.**](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_accuracy)
**How the three checks build on one another**

1. Choose the MCMC line-of-sight integration settings on the focused
   cosmology and nuisance draws.
2. Carry those settings into the [fiducial accuracy checks](#accuracy_checks).
   Measure how changes to CAMB and native grids affect the prediction,
   first one control at a time and then with all refinements combined.
3. [Validate the accepted complete baseline on 75 saved points](#nmodels_check)
   to measure the combined error away from the fiducial.

At each point increase only the number of integration nodes, holding
CAMB, input power, physical parameters and survey precision fixed.
The focused points set the accuracy needed for MCMC; the tails guide postprocessing.

Changing an input requires updating the likelihood class, applicable example
overrides and corresponding saved test configuration. The diagnostic does not copy
a refined setting into MCMC YAMLs.

`integration_accuracy` is the global integration-accuracy level. Each
$`C_\ell`$ is a weighted sum of its integrand at fixed Gauss–Legendre
nodes in comoving distance; raising the level increases the number of
nodes of every radial integral. Level 0 still uses a nonzero number of
nodes:

    cosmic shear: 96 nodes
    galaxy-galaxy lensing: 64 nodes
    galaxy clustering: 128 nodes

On top of the global level, three keys multiply the node count of one
observable only:

| Observable | Key | Shipped | Reference |
| --- | --- | ---: | ---: |
| **All integrations** | `integration_accuracy` | **0 / 1** | **7** |
| Cosmic shear $`C_\ell^{ss}`$ | `integration_accuracy_ss` | 1 | 2 |
| Galaxy–galaxy lensing $`C_\ell^{gs}`$ | `integration_accuracy_gs` | 1 | 2 |
| Galaxy clustering $`C_\ell^{gg}`$ | `integration_accuracy_gg` | 1 | 2 |

The expanded scan uses level 7 with local multipliers of 2 as its
reference (16384 nodes per rule). A finer level-7 setting with
multipliers of 4 checks reference stability.

The shipped global levels are 0 for cosmic shear and 1 for the joint
3×2pt examples; all local multipliers are 1. The non-Limber radial boost
and SVD rank are separate controls, described in the
[non-Limber checks](#nonlimber_checks).

#### Cosmologies and nuisance parameters <a name="native_integration_points"></a>

The MCMC settings must give $`\Delta\chi^2<0.2`$ at every focused point.
For each probe, use complete rows from the bounded NLA Fisher draws.
This preserves correlations among the sampled cosmology and nuisance parameters.
[Shear inputs](../fisher_reference/focused_nuisance_25.npz) ·
[3×2pt inputs](../fisher_reference/3x2pt/focused_nuisance_25.npz)

Each NLA Fisher forecast supplies 25 focused CPL draws. They vary all 27
sampled cosmological and nuisance coordinates for shear, or all 37 for
3×2pt, retaining their forecast correlations. The TATT test evaluates the
same points with its three additional alignment parameters fixed to the
values in `TATT_POINT`. It tests sensitivity to that choice of alignments.
The contours come from the NLA forecast.
All four comparisons passed at every focused draw. These focused checks
use level 7 with unit local multipliers as their reference. The largest
shear distances were
[$`4.4\times10^{-4}`$ for NLA](figures/focused_shear_nla.txt) and
[0.12 for TATT](figures/focused_shear_tatt.txt). For 3×2pt they were
[$`1.9\times10^{-4}`$ for NLA](figures/focused_3x2pt_nla.txt) and
[0.040 for TATT](figures/focused_3x2pt_tatt.txt).

#### Broad-prior stress points <a name="native_integration_selection"></a>

The tail check selects ten demanding points from the [50-point
numerical-accuracy check](#nmodels_check). Ten maximize
$`(A_s/A_s^{\rm fid})(b_i/b_i^{\rm fid})^2`$ across the ten lens bins.
The underlying KL prior fixes the alignment amplitudes. Each row is evaluated for shear,
2×2pt and 3×2pt with NLA and TATT. A warm-up at the fiducial fills the
caches before the ten measurements.

#### Shear refinement for postprocessing <a name="native_integration_results"></a>

A local multiplier can increase the node count for shear, galaxy–shear or
clustering while leaving the other integrals at their MCMC settings. Use the
measured distances at the demanding points to identify postprocessing candidates. A
miss in the broad prior alone does not establish that the MCMC settings need to
change.

The final YAML rows in the scan output show class defaults. The joint MCMC
example overrides the class level 0 with level 1 and unit local multipliers.
This setting reached a maximum $`\Delta\chi^2`$ of 0.0021 for NLA and 10.4
for TATT on these ten broad points. Moving to level 0 changed measured joint
native time by less than 1% in either alignment model. Level 2 with unit
multipliers passed all 60 stress comparisons, with a maximum of 0.169.
This refines the line-of-sight quadrature; radial boost 8 separately
refines the non-Limber radial grid when reweighting chains.

Each upper-panel marker is the **largest error among ten selected broad-prior
stress points**, relative to level 7 with local multipliers of 2. A marker above the dashed
$`\Delta\chi^2=0.2`$ line means at least one point fails, not that every point
fails. These are separate from the Fisher-focused MCMC checks.

**Conclusion.** Ten of 17 candidates pass all six probe/alignment
combinations at all ten stress points. The lowest-cost passing setting within
the 5% timing tie rule is level 2 with unit local multipliers; its largest
distance is 0.169 and its summed native time is 60.8% below the measured
level-7 (2, 2, 2) reference. The gray band marks the **native integration
controls selected for postprocessing**, level 2 with unit local multipliers.
With CAMB and other likelihood controls fixed, they pass the ten tested points
in all six families against both level-7 (2, 2, 2) and finer (4, 4, 4) grids.
The tested sample does not cover every point in the full prior. At the separate
broad point, L2 alone fails ($`\Delta\chi^2=0.925`$); the
[complete-model cost check](#accuracy_checks) shows that raising the other
controls makes it pass.
The separate focused tests
support the cheaper MCMC baseline; this tail result does not require raising it.

<img src="figures/native_integration_candidates.png" width="900" alt="Roman KL: 17 native settings, worst broad-prior errors, and runtime relative to level 7 with local multipliers of 2">

The lower panel shows the percentage change in mean CosmoLike evaluation time from
each probe and alignment model’s level-7 (2, 2, 2) reference. Zero means equal time and
negative values are faster.

[Six-family maxima and timings](figures/native_integration_selection.txt) ·
[Joint TATT values at each cosmology](figures/native_integration_3x2pt_tatt.txt).

#### Running the native integration check <a name="native_integration_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa loaded
(`source start_cocoa.sh`). The broad-prior timing comparison requires
eight OpenMP threads and one BLAS thread.

**Step 1:** Set eight OpenMP threads and one BLAS thread.

- Linux

      export OMP_NUM_THREADS=8 COCOA_TEST_OMP_THREADS=8 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=8 COCOA_TEST_OMP_THREADS=8 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step 2:** Check the MCMC settings on the four focused probe and IA combinations.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_accuracy.py -k focused_native_accuracy
```

**Step 3:** Measure the targeted tail errors and native costs.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_accuracy.py::TestNativeIntegrationAccuracy
```

The check writes the six per-likelihood tables, `native_integration_selection.txt`
and `native_integration_candidates.png` in `projects/roman_kl/chains/native_integration`.

**Step 4:** Redraw the broad-prior figure from a saved selection table.

```bash
python projects/roman_kl/tests/data_vector/test_accuracy.py --redraw-native projects/roman_kl/tests/data_vector/figures
```

### Accuracy checks (`test_accuracy.py`) <a name="accuracy_checks"></a>

Use the MCMC integration settings selected in the [native
check](#native_integration_accuracy). The fiducial tests read the frozen
configuration. They report differences and leave the project settings
unchanged.

At the frozen fiducial, let $`m_0`$ be the prediction at the MCMC settings and
$`m_1`$ the prediction after changing numerical settings. The single-setting scan uses 3×2pt with NLA. The combined checks
raise all settings together for cosmic shear, 2×2pt and 3×2pt, each
with NLA and TATT. Each check reports the dimensionless prediction distance
$`(m_1-m_0)^T C^{-1}(m_1-m_0)`$ using the same masked survey precision
and the same nuisance parameters in both evaluations. The single-setting scan
reuses that baseline prediction. The all-settings comparison uses the
following values. [Accuracy settings and their meaning](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_accuracy)

<a name="accuracy_raised_settings"></a>

| setting | raised to |
|---------|-----------|
| `accuracyboost` (cosmolike) | 3 |
| `integration_accuracy` (cosmolike) | 10 |
| `internal_accuracyboost` (cosmolike) | 2 |
| `kmax_boltzmann` (cosmolike) | 40 |
| `AccuracyBoost` (CAMB) | 2 |
| `k_per_logint` (CAMB) | 50 |
| `kmax` (CAMB) | 50 |

The measured Fourier band centers stay fixed; this check does not raise
the real-space transform cutoff `lmax`.

At the fiducial, refining all controls together gives the following
prediction distances under the retained survey precision.

| Data vector | NLA $`\Delta\chi^2`$ | TATT $`\Delta\chi^2`$ |
|---|---:|---:|
| Cosmic shear | 0.0073 | 0.11 |
| Galaxy clustering and galaxy–shear | 0.016 | 0.016 |
| Joint shear, galaxy–shear and clustering | 0.023 | 0.060 |

For the joint NLA fiducial, increasing the global native table boost to
3 moves the prediction by 0.025. Changing the quadrature level alone
to 10 gives 0.00018. Setting the native power cutoff to 40 and CAMB's
cutoff to 50 gives 0.0058. Raising CAMB's accuracy boost to 2 gives
0.0030, and increasing its samples per logarithmic wavenumber interval
to 50 gives 0.00020.

**Step 1:** Run the fiducial checks.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_accuracy.py::TestAccuracyAdvisory -k 'not nmodels'
```

**Step 2:** Confirm that the native setup accepts valid integration levels and
rejects values outside its range.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_accuracy.py::TestAccuracyBoundaries
```

A rejected case passes only when its process exits with the expected diagnostic.

#### Complete-model cost diagnostic <a name="accuracy_cost"></a>

To diagnose one broad point, use four OpenMP threads and one BLAS thread as in
[Running the tests](#run_tests). Seed 140 selects a broad draw with $`\Delta\chi^2=0.93`$ in
the [combined numerical-accuracy check](#nmodels_results). Inspect
the selected controls before timing.

**Step 1:** Check the parameter point and controls without building models.

```bash
python projects/roman_kl/tests/data_vector/test_accuracy.py diagnose --seed 140 --dry-run
```

**Step 2:** Measure the control grid against the high-controls local ×1 vector
and time ten changing points after warm-up. Use a fresh directory.

```bash
python projects/roman_kl/tests/data_vector/test_accuracy.py diagnose \
  --seed 140 --output /tmp/roman_kl_accuracy_base
```

**Step 3:** Rescore the saved vectors against a high-controls local ×4
reference, check local ×8 independently, and measure the native-selected
setting with raised other controls. This reproduces the published numerical
record without rerunning the original control grid.

```bash
python projects/roman_kl/tests/data_vector/test_accuracy.py diagnose \
  --seed 140 --refine-from /tmp/roman_kl_accuracy_base \
  --native-selection projects/roman_kl/tests/data_vector/figures/native_integration_selection.txt \
  --output /tmp/roman_kl_accuracy_refined
```

**Step 4:** Redraw the published figure from saved scores and timings.

```bash
python projects/roman_kl/tests/data_vector/test_accuracy.py diagnose --replot projects/roman_kl/tests/data_vector/figures/accuracy_diagnostic
```

<img src="figures/accuracy_diagnostic/accuracy_cost.png" width="900" alt="Roman KL seed 140: prediction distances against high-controls level 10 local ×4, independently checked against ×8, and relative full and CosmoLike costs for 30 measured configurations">

The level-10 local ×4 reference has 32,768 nodes per native rule and changes
by only $`\Delta\chi^2=2.21\times10^{-12}`$ against local ×8. This broad-tail
reference is separate from the [75-point accuracy baseline](#nmodels_check).
The MCMC baseline gives $`\Delta\chi^2=0.92849`$ here, and native L2(1, 1, 1)
alone gives 0.92452; neither passes 0.2. Raising only CosmoLike's Boltzmann
cutoff to 40 gives the smallest single-control distance, 0.62281, and also
fails. The **native L2(1, 1, 1) setting with raised other controls** passes
both references at $`\Delta\chi^2=4.72\times10^{-6}`$; its measured full and
CosmoLike times are 5.6% and 53.3% lower than their respective local ×4
reference times. The high-controls local ×1 case also passes. Red crosses
fail the dual-reference 0.2 rule, blue circles pass, and the gray reference
has zero distance by definition. Each timing mean uses ten changing
cosmology and nuisance points after warm-up at four OpenMP threads and one
BLAS thread.
[Scores and timings](figures/accuracy_diagnostic/diagnostic.json) ·
[Prediction vectors](figures/accuracy_diagnostic/vectors.npz) ·
[Finer reference vector](figures/accuracy_diagnostic/reference_stability.npz).

<details><summary>Run the same diagnostic for a different dark-energy model</summary>

Use a configured Roman KL Gaussian likelihood and CAMB model with a YAML
mapping of every sampled parameter at the target. Supply ten additional
rows with distinct cosmologies and nuisance values under that model's
priors. For a runnable CPL example, take the first saved broad draw:

```bash
python - <<'PYPOINT'
from pathlib import Path
import numpy as np
import yaml

bank = Path("projects/roman_kl/tests/fisher_reference/3x2pt")
row = np.genfromtxt(bank / "prior_25_joint.txt", names=True)[0]
point = {key: float(row[key]) for key in row.dtype.names}
Path("/tmp/roman_kl_cpl_point.yaml").write_text(yaml.safe_dump(point))
PYPOINT
```

Keep the column names and the first ten focused timing rows:

```bash
head -n 11 projects/roman_kl/tests/fisher_reference/3x2pt/focused_25_joint.txt \
  > /tmp/roman_kl_cpl_timing.txt
```

Check the resolved configuration, priors, complete coordinates and candidates:

```bash
python projects/roman_kl/tests/data_vector/test_accuracy.py diagnose \
  --config projects/roman_kl/tests/fisher_reference/3x2pt/benchmark.yaml \
  --point /tmp/roman_kl_cpl_point.yaml --timing-points /tmp/roman_kl_cpl_timing.txt --dry-run
```

Replace `--dry-run` with `--output /tmp/roman_kl_cpl_accuracy` to make the
measurements. For another implemented dark-energy model, supply its own
YAML and both sets of coordinates, and verify convergence of its refined
reference. Frozen ΛCDM scores and emulator training support apply only
to the physics and parameters for which they were established.

</details>

### The N-random-models check <a name="nmodels_check"></a>

[**Mechanism.**](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_nmodels)
**Carry the fiducial settings into the 75-point check.** The fiducial checks read the
[frozen 3×2pt configuration](../frozen/frozen_config_example2.py) for
example 2. Their output reports distances; it never writes the next
test's settings.

1. Put the accepted MCMC settings for CosmoLike in the [3×2pt class
   YAML](../../likelihood/combo_3x2pt.yaml). Check the [Evaluate
   YAML](../../EXAMPLE_EVALUATE2.yaml) for likelihood overrides and set its
   CAMB controls to the accepted values. Use the [native integration settings](#native_integration_accuracy) and the
   [MCMC CAMB settings](#camb_baseline). A deliberate baseline change also requires the affected
   [fiducial snapshot to be refreshed](#refreeze).
2. The 75-point check resolves that **live** Evaluate YAML with the class
   defaults. Its refined prediction uses the [raised settings table](#accuracy_raised_settings),
   implemented by `HIGH_ACCURACY_LIKELIHOOD` in [the project test settings](../cocoa_test_utils.py)
   and the shared high-accuracy CAMB settings. Keep these aligned with the table.
3. Run the command below. Check its printed MCMC settings for CosmoLike,
   CAMB boost and requested/effective transfer limits (10/10 Mpc⁻¹). The
   reference generator prints the refined controls (50/120 Mpc⁻¹). The
   focused test checks the resolved baseline and refined configurations,
   input coordinates, archive hashes and masked precision. A mismatch
   requires inspecting the changed input before regenerating references.

The combined comparison measures total numerical error at many points;
it cannot identify which control caused a discrepancy.

The 75 inputs comprise 50 broad and 25 joint 95% Fisher draws in the
35-parameter ΛCDM model. Native integration and emulator checks use
separate point banks.
[Original 50 inputs](../nmodels_points_example2.npz) ·
[25 focused inputs](../nmodels_focused_example2.npz)

#### Running the N-random-models check <a name="nmodels_running"></a>

Use the activated `Cocoa/` directory and the thread settings in
[Running the tests](#run_tests).

**Step 1:** Compare predictions at the MCMC settings with the saved vectors.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_accuracy.py -k nmodels
```

For a deliberate reference update, use the same environment and
record the accepted settings. The commands below evaluate the separately
saved input rows; they do not redraw or update the input banks. If the
broad reference or saved scores are replaced, the focused input bank
must also identify those new source hashes.

**Refresh the saved vectors**

**Step 1:** Recompute and save the pushed predictions.

```bash
python projects/roman_kl/tests/generate_frozen_reference.py --nmodels example2
```

If the broad archive changed, regenerate its MCMC scores before binding the
focused inputs to the new hashes.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_accuracy.py::TestAccuracyAdvisory::test_ax99_nmodels
```

**Step 2:** Refresh the refined predictions for the 25 focused inputs.

```bash
python projects/roman_kl/tests/generate_frozen_reference.py --nmodels-focused example2
```

#### How the points are drawn <a name="nmodels_draw"></a>

The original 50 points used seeds 137–186. The current [table](../nmodels_points_example2.npz) retains
31 eligible rows in their original slots and replaces the other 19. It records both seeds, the original
row index and the original archive’s Git revision and SHA-256. The loader checks the
table checksum and all current scalar and joint priors. Each draw satisfies the ten-bin
galaxy-amplitude cut. The [25 focused draws](../nmodels_focused_example2.npz)
come from the 37-parameter joint CPL Fisher precision conditioned on
$`w_0=-1, w_a=0`$. They vary all remaining 35 coordinates together within the
joint 95% Fisher ellipsoid and the model priors. Verify the coordinates with
the saved precision matrix and random seed:

```bash
python projects/roman_kl/tests/generate_frozen_reference.py --replay-focused-draws example2
```

These 75 draws test the joint ΛCDM example. The hybrid CPL comparison varies
both dark-energy coordinates.

#### The N-random-models figure <a name="nmodels_figure"></a>

Circles denote broad draws and triangles denote joint Fisher draws. The amplitude axis shows
the largest $A_s b_i^2/(A_s b_i^2)_{\rm fid}$ among the ten lens bins.
The dashed line marks $\Delta\chi^2=0.2$; colors saturate at 1. The upper-middle panel overlays the 68% and 95% marginalized contours
in $\Omega_m$ and $10^9 A_s$. Selection in 35 dimensions allows a point
outside a two-dimensional 95% contour. The upper-right panel shows the
same contours on tighter axes.
[Conditional ΛCDM contours](../fisher_reference/3x2pt/lcdm_accuracy_contours.json)

**Redraw the figure** from its saved points, scores and contours.

```bash
python projects/roman_kl/tests/generate_frozen_reference.py --plot-nmodels example2 --output /tmp/roman_kl_nmodels75.png
```

#### Measured N-random-models results <a name="nmodels_results"></a>

All 25 Fisher-focused draws pass the $`\Delta\chi^2<0.2`$ target.
Of the 50 broad draws, 36 pass. The broad median is 0.12 and the maximum is
4.9; the focused median is 0.026 and the maximum is 0.033. These distances
measure the combined change in CAMB sampling, CosmoLike grids and integration.

![Combined numerical accuracy at 50 broad and 25 joint Fisher-focused cosmologies](figures/accuracy_nmodels75_example2_seed137.png)

Read the [75 distances](figures/accuracy_nmodels75_example2_seed137.txt) and
use the [one-setting diagnostic](#accuracy_checks) to investigate a broad draw.

### Baryonic feedback checks <a name="baryon_checks"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_baryons):
the accuracy checks (BF) report the default-versus-pushed
$\Delta\chi^2$ with each feedback method on; the drift tests (BD) pin
each method's frozen prediction.

**Step 1:** Compare the accuracy settings for each feedback model.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_matter_power.py \
  -k TestBaryonAccuracyAdvisory
```

**Step 2:** Check the frozen feedback predictions.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_matter_power.py \
  -k "TestBaryonDrift"
```

An accuracy report measures the change under refinement. A drift failure
compares the same feedback method with its own stored prediction.

### The photo-z convention checks (`test_photoz_conventions.py`) <a name="photoz_conventions"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_photoz):
change one convention for reading the source and lens redshift
distributions and compare the prediction with the default using
$`\Delta\chi^2`$. The cosmology and nuisance parameters stay fixed.
Restoring the default must recover the original vector bit for bit in
the same process.

| Setting | Roman KL default | Alternative tested |
| --- | --- | --- |
| `photoz_interpolation_type` | `0`, cubic spline | `1`, linear |
| `photoz_interpolation_type` | `0`, cubic spline | `2`, monotone Steffen |
| `photoz_zmid_convention` | `0`, left bin edges (`Z_LOW`) | `1`, sample points (`Z_MID`) |

The default reads the z column of the n(z) files as left bin edges, so
each tabulated value sits at the center of its bin. The sample-point
alternative places the value at the recorded redshift, half a bin
width lower.

The check evaluates the frozen cosmic-shear fiducial under the default,
each alternative and the default again.

| Convention | Result |
| --- | --- |
| default | $`\chi^2 = 6.76\times10^{-11}`$, the [frozen reference](../frozen/reference_chi2.json) |
| linear | $`\Delta\chi^2 = 1.9\times10^{-5}`$ |
| Steffen | $`\Delta\chi^2 = 1.39\times10^{-6}`$ |
| Z_MID | $`\Delta\chi^2 = 2.16`$ |

[Saved measured values](figures/photoz_conventions_example1.json)

Either interpolant change is far below the survey's statistical
precision; the half-bin z-column reading is the one convention that
matters at this precision.

Use the activated Cocoa directory and the thread settings in
[Running the tests](#run_tests).

**Step 1:** Run the convention and restoration assertions.

```bash
python -m pytest -s -v \
  projects/roman_kl/tests/data_vector/test_photoz_conventions.py::TestPhotozConventions::test_photoz_conventions
```

**Step 2 (optional):** Regenerate both figures in a new output
directory, which keeps the published images intact.

```bash
python projects/roman_kl/tests/data_vector/generate_photoz_convention_figure.py \
  --output-dir /tmp/roman_kl_photoz
```

This builds four NLA cosmic-shear models at the same frozen fiducial:
the default cubic spline with lower bin edges, the midpoint reading,
linear interpolation and Steffen interpolation. Each panel compares
one source-bin pair with the default prediction. The command writes
`/tmp/roman_kl_photoz/photoz_zmid_dcl.png` and
`/tmp/roman_kl_photoz/photoz_interp_dcl.png`. Without `--output-dir`, it
regenerates the two PNGs beside the script in `tests/data_vector/`.
The prediction vectors are temporary; generating the figures evaluates
the models again.

The fractional change divides by the default band power. Near a zero crossing a large ratio can represent a small absolute difference.

![Roman KL shear band-power change when redshifts are assigned at the cell midpoint](photoz_zmid_dcl.png)

![Roman KL shear band-power changes for alternative redshift interpolation schemes](photoz_interp_dcl.png)

#### Redshift-table state (`test_nz_cache_roundtrip.py`) <a name="nz_cache_roundtrip"></a>

Run the synthetic histogram checks without CAMB:

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_nz_cache_roundtrip.py
```

Each test name identifies the reader convention, reconstruction or
interpolant under study. Changing a choice must update both the sampled
curves and their bin means; restoring it must recover their original
values bit for bit. The pass lines identify the restored convention or
interpolant.

### The non-Limber checks <a name="nonlimber_checks"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_nonlimber):
keep the cosmology, nuisance parameters and CAMB spectra fixed. Change
one projection and measure $`\Delta\chi^2`$ on the retained data rows
using the full covariance. Only the selected probe may change, and
restoring the default must recover the original prediction bit for bit.

The Limber approximation replaces the exact line-of-sight projection of
the three-dimensional power spectrum with the power at the single
wavenumber $`k=(\ell+1/2)/\chi`$, where $`\chi`$ is the comoving
distance; it is accurate at high multipoles $`\ell`$ and for broad
redshift kernels. For either switch, `1` uses Limber at every
multipole, and `0` uses the non-Limber calculation below the cap
`lmax_nonlimber`: there CosmoLike projects the linear power with
spherical Bessel functions and adds the remaining nonlinear correction
in Limber (the FKEM method).

| Observable | Setting | Roman KL default |
| --- | --- | --- |
| Galaxy–galaxy lensing | `adopt_limber_gs` | `0` |
| Galaxy clustering | `adopt_limber_gg` | `0` |
| FKEM cap | `lmax_nonlimber` | `225` |
| Clustering engine | `nonlimber_lowrank_gg` | `1` (SVD) |
| SVD rank | `nonlimber_lowrank_rank` | `2` |
| SVD cap | `nonlimber_lowrank_lmax` | `4000` |
| Radial grid boost | `nonlimber_accuracyboost` | `4 (3x2pt), 1 (shear)` |
| Radial grid end (redshift) | `nonlimber_zmax` | `4.5` |

Galaxy clustering uses the SVD projection: rank counts separable terms
in $`\sqrt{P_g(k,z)}`$ per lens bin, and the clustering cap selects the
multipoles where those terms are projected. All 20 measured band centers
lie below 4000. Galaxy–shear keeps FKEM to cap 225 in every sampling and
postprocessing comparison. At the frozen NLA fiducial, replacing the
default projection with Limber at every multipole gives the following
prediction distances, with one probe changed at a time.

- Galaxy–shear gives $`\Delta\chi^2=0.103`$; the test requires this
  value within 5%.
- Galaxy clustering gives $`\Delta\chi^2=47.3`$; the test requires this
  value within 5%.

Switching clustering to FKEM with cap 225 gives $`\Delta\chi^2=0.43`$.
[Saved fiducial comparison](figures/nonlimber_lowrank_fiducial.json)
Each test verifies an exact return to SVD and unchanged shear and
galaxy–shear blocks.

Use the activated Cocoa directory and the thread settings in
[Running the tests](#run_tests).

**Step 1:** Run the projection comparisons.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_nonlimber.py -k 'TestNonLimberGG or TestNonLimberGGL or TestNonLimberLowrankGG'
```

**Why cover all clustering bands?** The cap comparison uses the same
25 broad prior draws and 25 focused 35-parameter ΛCDM draws in each
calculation. The focused forecast used FKEM cap 225, radial boost 4 and integration level 1
with both early exits disabled. The 25 broad draws vary every sampled cosmological
and nuisance coordinate. All ten quadratic galaxy biases are fixed
to zero. The diamond is the fiducial, separate from both groups.

![Clustering projection at six caps, fixed quadratic bias](figures/nonlimber_clustering_caps.png)

The left panel compares FKEM with SVD rank 16 at the same cap.
The middle and right panels compare each engine with its own cap-2000
prediction. Against 2000, cap 600 gives maxima 0.025 and 0.022 on the
focused draws for FKEM and SVD, respectively. Both pass 5/25 broad
draws, with maxima 20 and 16. The cap-1500 broad counts are 22/25 and
19/25. The galaxy–shear prediction is held fixed at cap 225. Three
measured bands lie above 2000, so that cap is a finite comparator.


**Step 1:** Reevaluate the archived coordinates with the six clustering caps.

```bash
python projects/roman_kl/tests/data_vector/nonlimber_settings_scan.py --clustering-caps --archived-points projects/roman_kl/tests/data_vector/figures/nonlimber_clustering_caps.npz --output /tmp/roman_kl_clustering_caps.npz
```

**Step 2:** Redraw the six-cap comparison from saved scores.

```bash
python projects/roman_kl/tests/data_vector/nonlimber_settings_scan.py --redraw-engine-caps projects/roman_kl/tests/data_vector/figures/nonlimber_clustering_caps.npz --output /tmp/roman_kl_clustering_caps.png
```

The [four-cap comparison](figures/nonlimber_engine_caps.png) changes the
clustering and galaxy–shear caps together. Its [saved vectors and scores](figures/nonlimber_engine_caps.npz)
contain both diagonal-block contributions and their signed covariance cross term.

**Step 3:** Reproduce that matched-cap comparison at the same archived points.

```bash
python projects/roman_kl/tests/data_vector/nonlimber_settings_scan.py --engine-caps --archived-points projects/roman_kl/tests/data_vector/figures/nonlimber_engine_caps.npz --output /tmp/roman_kl_engine_caps.npz
```

#### Clustering settings for sampling and reweighting <a name="nonlimber_kl_settings"></a>

The [project summary](../../README.md#non-limber-galaxy-clustering)
uses the conditional Fisher draws from the SVD reference. It compares
FKEM at caps 225 and 4000, and SVD rank 2 at radial boosts 4 and 8,
with SVD rank 16 at boost 16. All four comparisons retain the entire
survey vector, its covariance, and the same galaxy–shear cap of 225.
The FKEM cap-4000 diagnostic builds its clustering bands directly and
joins them to the same point’s radial-4 galaxy–shear prediction at 225.

| Clustering setting | Focused max Δχ² (pass) | Broad max Δχ² (pass) |
| --- | ---: | ---: |
| FKEM, cap 225, boost 4 | 0.54 (0/25) | 74 (0/25) |
| FKEM, cap 4000, boost 4 | 0.068 (25/25) | 15 (8/25) |
| SVD rank 2, cap 4000, boost 4 | 0.0054 (25/25) | 0.45 (24/25) |
| SVD rank 2, cap 4000, boost 8 | 0.0030 (25/25) | 0.047 (25/25) |

Parentheses count draws below 0.2. Both maxima are distances against SVD rank 16 at radial
boost 16, using the full survey inverse covariance. The command requires both
SVD rank-2 settings to pass all 25 focused draws. It reports broad draws and
FKEM comparisons separately. Focused draws set the MCMC accuracy floor;
broad draws guide the postprocessing check.
On the same ten saved changing points after warm-up at four OpenMP threads
and one BLAS thread,
the cap-4000 complete evaluation was 0.069% slower and its CosmoLike
component was 2.44% slower than cap 600, with the same rank-2 and
galaxy–shear controls. The cap-4000 MCMC choice covers all
measured clustering bands at negligible measured extra cost in this workload,
providing robustness beyond the focused acceptance floor.
[Saved cap timings](figures/nonlimber_bias/rank2_limit_timing_summary.json)

**Step 1:** Evaluate the two FKEM caps and three SVD settings.

```bash
python projects/roman_kl/tests/data_vector/nonlimber_settings_scan.py --radial-ranks --archived-points projects/roman_kl/tests/data_vector/figures/nonlimber_reference_summary.npz --output /tmp/roman_kl_reference.npz
```

**Step 2:** Redraw the four-panel summary from its saved archive.

```bash
python projects/roman_kl/tests/data_vector/nonlimber_settings_scan.py --redraw-engine-caps projects/roman_kl/tests/data_vector/figures/nonlimber_reference_summary.npz --output /tmp/roman_kl_reference.png
```

**Clustering with quadratic bias.** The [separate bias study](figures/nonlimber_bias/)
adds one free quadratic density bias in each of ten lens bins, each with a flat
prior from −3 to 3. Both projection studies use ΛCDM. The 25 focused free-bias
draws come from a 45-parameter FKEM Fisher forecast at cap 600 and nonzero
quadratic bias. The 25 broad draws come from the priors. All 45 coordinates
vary together. The 35-parameter comparison above fixes all quadratic biases to zero.

At matched clustering cap 600, FKEM and rank-16 SVD agree within
$`\Delta\chi^2<0.2`$ at all 25 focused points (maximum 0.044); eight
of the 25 broad draws pass. At matched cap 1000, the focused maximum
is 0.047 and the same eight broad draws pass.
[Saved scores for both caps](figures/nonlimber_bias/bias_comparison.json)

![Roman KL FKEM versus SVD rank 16 with ten free quadratic biases at matched clustering cap 600](figures/nonlimber_bias/bias_comparison.png)

At clustering cap 4000, galaxy–shear cap 225 and radial boost 4, FKEM and
two-term SVD agree within $`\Delta\chi^2<0.2`$ at all 25 focused points
(maximum 0.052). Only five broad draws pass; the median distance is 1.3 and
the largest is $`1.2\times10^5`$. These distances measure disagreement
between finite projection calculations on the same inputs. At the worst broad
draw, both methods give a negative galaxy auto-spectrum in the highest band
of lens bin 1. Agreement between projections alone cannot establish whether
the bias model is physically valid there.

![Comparison of galaxy-clustering predictions across ten free quadratic biases](figures/nonlimber_bias/all_gg_engines.png)

Within SVD at cap 4000 and rank 2, changing radial boost 4 to 16 gives a
maximum distance of 0.0016 over the focused draws. Three broad draws exceed
0.2 and the largest distance is 0.87. Starting at boost 8 puts all 50 below
0.0029 relative to boost 16. Quadratic bias changes galaxy physics, rank sets
the number of separable terms and radial boost controls integration resolution.

**Step 1:** Copy the measured point bank and Fisher contours into a fresh
working directory.

```bash
cp -R projects/roman_kl/tests/data_vector/figures/nonlimber_bias /tmp/roman_kl_free_bias
```

**Step 2:** Compare FKEM and SVD at clustering cap 4000 with the same
galaxy–shear prediction at 225.

```bash
python projects/roman_kl/tests/data_vector/test_nonlimber.py --bias-study all-gg --output /tmp/roman_kl_free_bias
```

**Step 3:** Redraw the saved FKEM–SVD comparison.

```bash
python projects/roman_kl/tests/data_vector/test_nonlimber.py --bias-study redraw-all-gg --output /tmp/roman_kl_free_bias
```

**Step 4:** Redraw the saved matched-cap 600 and 1000 comparisons.

```bash
python projects/roman_kl/tests/data_vector/test_nonlimber.py --bias-study redraw-comparison --output /tmp/roman_kl_free_bias
```

#### Reweighting a Roman KL joint chain <a name="nonlimber_kl_reweighting"></a>

The joint chain uses two SVD terms per lens bin for galaxy clustering,
a clustering cap of 4000, a galaxy–shear cap of 225, and radial boost 4.
To check the sensitivity of the inference to radial integration, evaluate
the same parameter samples with radial boost 8. Retain the same clustering
rank, multipole caps, integration level 1, priors, survey inputs and scale cuts.
The comparison evaluates both clustering and galaxy–shear on the finer
radial grid.

The case 2 and case 3 postprocessing files also replace the EMUL2 matter
power predictions with CAMB. From the Cocoa directory, run the file
matching the saved chain.

**Case 2:** Reweight the joint ΛCDM chain.

```bash
cobaya-run ./projects/roman_kl/post/EXAMPLE_POST2.yaml
```

**Case 3:** Reweight the joint CPL chain.

```bash
cobaya-run ./projects/roman_kl/post/EXAMPLE_POST3.yaml
```

Each file reads the chain named by `output` and writes the reweighted chain
under `post.suffix`. Its log weights include both the theory switch and the
change in radial sampling. Compare the effective sample size and parameter
constraints before and after reweighting.

For a case 2 chain sampled with CAMB, isolate the radial change using the
following file, `post_radial.yaml`, in the Cocoa directory. With the same
prior, Cobaya adds the new minus the old log likelihood to each log weight.

```yaml
output: ./projects/roman_kl/chains/EXAMPLE_MCMC2
post:
  suffix: radial8
  remove:
    likelihood:
    - roman_kl.combo_3x2pt
  add:
    likelihood:
      roman_kl.combo_3x2pt:
        path: ./external_modules/data/roman_kl
        integration_accuracy: 1
        nonlimber_accuracyboost: 8.0
```

```bash
cobaya-run post_radial.yaml
```

### The sector-ladder cache check <a name="cache_ladder"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_cache_ladder):
CosmoLike keeps the tables computed for each group of parameters (a
"sector") and rebuilds a table only when its group changes. The test
walks a ladder of sectors in one process: three steps each of
cosmology, intrinsic alignment, source photo-z shifts, lens photo-z
shifts and shear calibration. Each step must change the prediction.

A second model walks the ladder in reverse order and must reach the
same final vector bit for bit. Returning to the final point after a
step that moves every sector at once must reproduce the stored vector
and $`\chi^2`$. Each shear-calibration step must rescale the
prediction by the analytic factor $`(1+m_i)(1+m_j)`$ to a relative
error of $`10^{-12}`$, where $`m_i`$ and $`m_j`$ are the multiplicative
shear calibrations of source bins $`i`$ and $`j`$. An identical update
must preserve the vector bit for bit.

| 3x2pt model | Configuration |
| --- | --- |
| NLA | frozen `example2` (`EXAMPLE_EVALUATE2.yaml`) |
| TATT | frozen `example2` with the TATT point |

The TATT ladder starts from nonzero tidal amplitudes, so its steps
exercise the FAST-PT tables that NLA never uses.

Use the activated Cocoa directory and the thread settings in
[Running the tests](#run_tests).

**Step 1:** Run the cache checks.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_cache_consistency.py \
  -k "TestCacheConsistency"
```

To run only the NLA case, use this alternative:

```bash
python -m pytest -s -v \
  projects/roman_kl/tests/data_vector/test_cache_consistency.py::TestCacheConsistency::test_cache_consistency_nla
```

### Setting sequences <a name="setting_sequences"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_sequences):
change settings in an initialized likelihood, as a notebook does
between evaluations, and compare the prediction bit for bit with a
fresh process that saw only the final settings. When a change would
invalidate the loaded data layout, the test instead checks the native
refusal that names the required reinitialization.

The sequences start from the cosmic-shear example (ten source bins)
and the 3x2pt example (ten lens bins), in NLA and TATT. They change
the redshift bin counts, intrinsic alignment, galaxy bias, the linear
or nonlinear power selection and the `antilles-2` baryonic-feedback
scenario. They also rebuild the 2x2pt model and check that a second
model begins from its own settings in the same process.

Use the activated Cocoa directory and the thread settings in
[Running the tests](#run_tests).

**Step 1:** Run the setting sequences.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_cache_consistency.py \
  -k "TestSettingSequences"
```

Read each `change` line for the operation and its arguments. For a
supported update, the number of entries and `in-process == fresh` compare
the current vector with an independent process at that setting. A
rejected change passes only when the child exits with an error and the
test finds the required diagnostic. The summary prints that message.


To list the exact selectable node IDs without evaluating a model:

```bash
python -m pytest --collect-only -q -o addopts='' \
  projects/roman_kl/tests/data_vector/test_cache_consistency.py
```

The empty `addopts` clears this project's verbose default for discovery.
Copy a printed `file::class::method` after `pytest -s -v`, using the
project path shown above.

### The non-Limber early-exit tolerance checks <a name="nonlimber_tolerance"></a>

Fourier band powers evaluate fixed band centers and do not use the real-space
adaptive multipole-block early exit. Changing only the configured clustering
and galaxy–shear tolerances (0.002 and 0.01) must leave their predictions
bitwise unchanged; this checks the implementation state. Accuracy of the
chosen finite non-Limber cap is assessed by full-covariance $\Delta\chi^2$
on Fisher-focused points; runtime choices use saved paired timings in the
[cap comparison](#nonlimber_checks).
Broad-prior tails guide postprocessing. The derivative tests disable both
exits. The separate Limber-switch checks in that section score a different
change to the projection.

The rank-2 cap-4000 MCMC setting passes all 25 focused points against the
raised comparison (maximum 0.0054), and its complete-evaluation time is
0.069% above cap 600 on the saved timed workload.
[Saved timing record](figures/nonlimber_bias/rank2_limit_timing_summary.json)

**Step 1:** Run the independent tolerance, stencil and return-to-baseline checks.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_nonlimber.py::TestNonLimberTolerance
```

The [CPL evaluation](../../EXAMPLE_EVALUATE3.yaml) varies physical $`w_0`$, $`w_a`$
and the last lens-bin bias separately. At caps 150 and 200 the FKEM
fourth-difference statistic was $`5.1\times10^{-2}`$ for $`w_0`$ and
$`1.6\times10^{-2}`$ for $`w_a`$. Both exceed the absolute $`6.0\times10^{-3}`$
bound, so the FKEM handoff regression fails. The statistic includes physical
curvature and numerical variation. This check explicitly selects the two FKEM
caps. The joint MCMC examples use SVD rank 2 and cap 4000 for clustering.
Rank-5 SVD passed its comparison to FKEM at 150 and 200, and the test restored
the MCMC configuration bit for bit.

## Hybrid-emulator accuracy test <a name="hybrid-emulator-accuracy-test"></a>

**Mechanism.** [The driver](../compare_emulator_camb.py) compares a pure
EMUL2 prediction with a separate CAMB prediction at 25 broad and 25
focused joint cosmology–nuisance points per probe. Both use the same
$H_0$, HMCode2020 prescription, mask and survey precision. EMUL2 supplies
its own distances, matter power, sound horizon and $\sigma_8$. Differences can arise from the emulated
physics, wavenumber coverage and extrapolation.

<!-- hybrid-emulator figure -->

### Analysis and emulator bounds <a name="emulator_training_range"></a>

Each comparison intersects the sampled priors with the analysis limits
below and the emulator support cuts. Archived points and plots retain the
ranges recorded when they were generated.

| Parameter | Range |
| --- | --- |
| Total matter density | 0.2 < Ωm < 0.475 |
| Scalar spectral index | 0.89 ≤ nₛ ≤ 1.04, within the example prior |
| Primordial amplitude | 1 < 10⁹ Aₛ ≤ 3.5 |
| Hubble constant | H₀ < 85 km/s/Mpc |
| Present dark-energy equation of state in CPL | w₀ > −2 |
| Early-time dark-energy equation of state | w₀ + wₐ < −0.4 |
| Physical baryon density | Ωb (H₀ / 100)² < 0.035 |

The EMUL2 comparisons also apply the background emulator's support limits
$`w_0\geq-1.35,\; w_0+w_a\leq-0.7`$ and the matter-power comparison's
CAMB $`\sigma_8`$ window $`[0.6,1.0]`$. The native forecast uses the
analysis priors. The emulator-specific focused table preserves the rows
that meet the extra support cuts and records the weighted replacements.
[EMUL2 configuration](../../EXAMPLE_EMUL2_EVALUATE3.yaml)

### Saved comparison figures <a name="emulator_figures"></a>

Open symbols show broad draws and filled symbols show focused draws.
Solid and dashed curves show the 68% and 95% nuisance-marginalized Fisher
regions. Both benchmarks use one massive neutrino with total mass 0.06 eV,
the MCMC CAMB settings (1.05/10/10) and unit local factors. The 3×2pt
benchmark uses integration level 1 and SVD rank 2 with a clustering cap
of 4,000 and a galaxy–shear cap of 225. All 100 coordinate-matched pairs
were finite and inside the support cuts. Each row contains 25 draws.

| Probe and draws | Median Δχ² | Maximum Δχ² | Δχ² < 0.2 | Δχ² < 1 |
| --- | ---: | ---: | ---: | ---: |
| Shear, broad | 0.39 | 12 | 5 | 16 |
| Shear, focused | 0.21 | 1.4 | 12 | 23 |
| 3×2pt, broad | 31 | 1.0 × 10³ | 0 | 0 |
| 3×2pt, focused | 1.2 | 5.4 | 0 | 12 |

With these settings, EMUL2 misses
the 3×2pt target even inside the sampled forecast region. Reweight
EMUL2 chains with CAMB before reporting constraints.

**Cosmic shear**

![Roman KL shear EMUL2 prediction distances from CAMB](figures/emulator_precision.png)

**Full 3×2pt**

![Roman KL joint EMUL2 prediction distances from CAMB](figures/emulator_precision_3x2pt.png)

[Prediction scores and input hashes](figures/emulator_precision.json).

### Benchmarks and the physics guard <a name="emulator_benchmarks"></a>

E5, the pytest wrapper of this comparison in `test_emul2.py`, reads the
saved `benchmark.yaml` for [cosmic shear](../fisher_reference/)
or [full 3×2pt](../fisher_reference/3x2pt/).
The benchmark fixes the likelihood, data selection, sampled parameters,
fiducial and normal numerical controls.

**Physics guard.** Each benchmark carries the CAMB block of its example:
plain `mead2020` with `nnu: 3.046` and `standard_neutrino_neff: 3.046`.
Before any model is built, E5, the [FoM screen](#fom-convergence) and the
[regeneration](#fisher_reference_regeneration) refuse a benchmark whose
CAMB block differs. E5 also refuses a saved reference, or a focused
table taken from one, whose recorded physics differs or is missing. The
error names the file, each difference and the regeneration command.

Each CPL probe has 25 broad-prior and
25 focused draws. All 27 shear or 37 joint cosmology and nuisance coordinates vary
together. The joint emulator comparison requires draws inside its training
support. The [25 joint focused draws](../fisher_reference/3x2pt/focused_25_emulator.txt)
retain 24 rows of the joint native bank and use the next eligible weighted
Fisher draw for the remaining row. Both routes receive identical coordinates.
[Draw selection](../fisher_reference/3x2pt/focused_25_emulator_provenance.json)
records the excluded row and the model limit.

### Running the comparison <a name="emulator_running"></a>

Run from activated Cocoa. The installed emulator weights are the default.
To select another candidate, set `EMULATOR_CODE_DIR` and `EMULATOR_DATA_DIR`.
The model checkout must contain
`emulmps/w0wa_mead2020/emulator_mead2020.keras` and its `metadata.joblib`.

Use the four OpenMP threads and single BLAS thread from
[Running the tests](#run_tests). Choose one route:

- Pytest

      python -m pytest -s -v projects/roman_kl/tests/data_vector/test_emul2.py -k e5

- Serial

      python projects/roman_kl/tests/compare_emulator_camb.py --advisory \
        --output projects/roman_kl/chains/emulator_check/shear

- Linux MPI

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py \
        projects/roman_kl/tests/compare_emulator_camb.py --mpi --advisory

- macOS (arm) MPI

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/roman_kl/tests/compare_emulator_camb.py --mpi --advisory

For full 3×2pt, add `--probe 3x2pt`. In the serial command also change
the output directory from `emulator_check/shear` to `emulator_check/3x2pt`.
Omit `--advisory` to enforce the standalone threshold of $`\Delta\chi^2 < 0.2`$.
Use `--limit` to set another threshold. A custom draw uses `--models`
and `--seed`.

The shared plot uses saved 68% and 95% bounded Fisher contours with
nuisance parameters marginalized. The reference records the matrix, priors,
fiducial and data selection. Use `--fisher-reference` to select a saved
reference directory or `--no-fisher` to show only the comparison points.

### Plot a saved comparison <a name="emulator_plot"></a>

Redraw the serial run above from its saved points, distances and contours:

```bash
python projects/roman_kl/tests/compare_emulator_camb.py --plot-only projects/roman_kl/chains/emulator_check/shear
```

### Regenerating the saved reference <a name="fisher_reference_regeneration"></a>

`check_fom_convergence.py --save-fisher-contours` prepares a contour
calibration for one benchmark. It runs the [quick FoM screen](#fom-convergence)
and draws bounded samples. The native comparison points and the
emulator-specific supported rows are recorded separately.

Use the activated `Cocoa/` directory and the thread settings of
[FoM convergence](#fom-convergence). The commands below use the macOS
launcher; on Linux, use the `mpirun` options of that section.

**Step 1:** Compute a candidate reference for one probe.

- shear

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/roman_kl/tests/check_fom_convergence.py --mpi \
        --probe shear --save-fisher-contours \
        --output projects/roman_kl/chains/fisher_reference_candidate/shear

- 3×2pt

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/roman_kl/tests/check_fom_convergence.py --mpi \
        --probe 3x2pt --save-fisher-contours \
        --output projects/roman_kl/chains/fisher_reference_candidate/3x2pt

The run writes the candidate to `reference/` inside the output folder;
`tests/fisher_reference/` is not changed.

**Step 2:** Review the candidate calibration against the probe's physics,
selection and priors before installing its contour files. Preserve the saved
joint comparison points and their provenance separately.

## FoM convergence <a name="fom-convergence"></a>

**Result: which setting Fisher forecasts use.** Every Fisher forecast
of this project uses the setting in bold in the
[ladder below](#fom_ladder_results):

| Control | Examples (MCMC) | Fisher |
| --- | ---: | ---: |
| CosmoLike `accuracyboost` | 1 | 2 |
| CosmoLike `integration_accuracy` (shear / 3×2pt) | 0 / 1 | 1 / 2 |
| CosmoLike `nonlimber_accuracyboost` (shear / 3×2pt) | 1 / 4 | 1 / 4 |
| CAMB `AccuracyBoost` | 1.05 | 2 |
| CAMB `k_per_logint` | 10 | 50 |
| Non-Limber early exit (`nonlimber_tolerance_gg`, `_gs`) | 0.002, 0.01 | off (0, 0) |

**How it differs from the examples.** The Fisher setting raises the
CosmoLike controls and CAMB together (CAMB `AccuracyBoost` 1.05 → 2 and
`k_per_logint` 10 → 50), and it turns the non-Limber early exit off for
every derivative, because a switch multipole that moves with the
parameters puts steps into the finite-difference derivatives
([non-Limber early-exit checks](#nonlimber_tolerance)).

The full Fisher baseline starts from the MCMC settings for CosmoLike and CAMB.
Every derivative disables both early exits. Galaxy–shear uses FKEM to cap 225;
galaxy clustering uses SVD rank 2 to cap 4000. All local integration multipliers stay at 1.
The radial boost stays at 1 for shear and 4 for 3×2pt.
[FoM driver](../check_fom_convergence.py) · [Non-Limber checks](#nonlimber_tolerance)

### Reading the FoM changes along the ladder <a name="fom_ladder_results"></a>

Each probe checks three parameter pairs individually at a 1% tolerance.
The pairs are $`(w_0,w_a)`$ and $`(A_s,\Omega_{\rm m})`$ with dark energy free, and
$`(A_s,\Omega_{\rm m})`$ with dark energy fixed to ΛCDM. The fixed case
removes the dark-energy rows and columns before Fisher inversion.

The CAMB column gives `AccuracyBoost` / `k_per_logint`. The last two
columns give the largest absolute estimated FoM change from the
preceding row across the three parameter pairs.

Integration levels are listed as shear / 3×2pt. The local radial
multiplier stays at 1 for shear and 4 for 3×2pt. The joint stages retain
SVD rank 2 and cap 4000 for clustering, FKEM cap 225 for galaxy–shear,
and zero for both early-exit tolerances.

| Native global boost | Integration level | CAMB | Shear | 3×2pt |
|---:|---:|---:|---:|---:|
| 1 | 0 / 1 | 1.05 / 10 | — | — |
| **2** | **1 / 2** | **2 / 50** | **1.2%** | **2.8%** |
| 3 | 2 / 3 | 3 / 75 | 0.011% | 0.095% |
| 4 | 3 / 4 | 4 / 100 | 0.0025% | 0.0077% |

The bold row gives the selected derivative settings. Each of the next two
refinements changes every estimated figure of merit by less than 1%. [Shear estimates
and settings](../fisher_reference/fom_accuracy.tsv) · [3×2pt estimates and
settings](../fisher_reference/3x2pt/fom_accuracy.tsv).

### What the FoM measures <a name="fom_definition"></a>

The figure of merit (FoM) measures how tightly the forecast constrains
a chosen pair of parameters after the nuisance parameters are allowed
to vary. It is the inverse area scale
$`1/\sqrt{\det C_{\mathrm{pair}}}`$, where $`C_{\mathrm{pair}}`$ is the
$`2\times2`$ block of the inverse Fisher matrix for that pair, with
nuisance parameters marginalized in the Gaussian approximation. Each
run reports three targets from the same Fisher matrix:

| Target | Pair | Other dark-energy parameters |
| --- | --- | --- |
| CPL | $`(w_0, w_a)`$ | none |
| amplitude, CPL | $`(10^9 A_s, \Omega_m)`$ | $`w_0, w_a`$ marginalized |
| amplitude, ΛCDM | $`(10^9 A_s, \Omega_m)`$ | $`w_0=-1`$, $`w_a=0`$ fixed |

The sampled pair $`(w_0, w_0+w_a)`$ has the same ellipse area as
$`(w_0, w_a)`$. The ΛCDM target fixes the dark-energy pair at the
fiducial, so it needs a fiducial at $`w_0=-1`$, $`w_a=0`$: the standard
forecast runs at the Evaluate fiducial and removes the dark-energy rows
and columns before inverting the Fisher matrix. Gaussian prior curvature
enters the Fisher matrix, and prior bounds limit the stencil positions.

**Mechanism.** The test computes every derivative at the default
settings. To estimate numerical noise it takes fourth differences of the
five predictions used for each derivative. By default, the step is 2.5%
of a nonzero fiducial magnitude or one tenth of the proposal width at
zero. All steps fit inside the priors.

### Why one full Fisher calculation is enough for this estimate <a name="fom_noise_model"></a>

Numerical noise in a data-vector derivative can look like extra
information and artificially tighten a forecast. Let $`D`$ contain the derivatives of the
predicted data vector with respect to all cosmological and nuisance
parameters. With data covariance $`C`$ and Gaussian-prior precision $`P`$,
the default calculation gives $`F_0=D^{\mathrm{T}}C^{-1}D+P`$,
$`S=F_0^{-1}`$ and $`\mathrm{FoM}=[\det S_{ww}]^{-1/2}`$. Here $`w`$
denotes the dark-energy pair; taking its 2×2 block from the **full
inverse** $`S`$ includes the marginalization over the other parameters.

The noise model assigns an average diagonal Fisher contribution
$`a_j=\langle e_j^{\mathrm{T}}C^{-1}e_j\rangle`$ to derivative $`j`$, where
$`e_j`$ is the derivative error. To first order the FoM then changes by
$`\delta\ln\mathrm{FoM}\simeq\frac{1}{2}\sum_j R_j^2\,a_j\,\sigma_j^2`$,
with $`\sigma_j^2=S_{jj}`$ the marginalized variance of parameter $`j`$ and
$`R_j^2=S_{j,w}S_{ww}^{-1}S_{w,j}/\sigma_j^2`$ the fraction of that variance
shared with the dark-energy pair. Noise therefore matters most in the
derivatives with large weights $`R_j^2\sigma_j^2`$; the test refines only
those selected derivatives at each higher setting.

The estimate treats derivative errors as centered and uncorrelated. At
each setting $`q`$, add the inverse-covariance-weighted noise estimates
from the same selected columns to the diagonal of the full baseline:

```math
F_q \simeq F_0 + \mathrm{diag}(a_q), \qquad S_q = F_q^{-1}.
```

The reported ratio evaluates
$`\mathrm{FoM}[F_0+\mathrm{diag}(a_q)]/\mathrm{FoM}[F_0+\mathrm{diag}(a_0)]`$
directly. Here the numerator uses the noise estimates at the refined
settings and the denominator uses the same columns at baseline derivative settings.
Only the baseline needs all derivatives. A small ratio change
estimates convergence within this noise model; it does not constrain
smooth shifts or errors in columns left unmeasured.

### Quick screen <a name="fom_quick_screen"></a>

Run the default short global ladder for both probes. The radial boost
stays fixed and all three targets use the same full baseline Fisher
matrix. The shear-only calculation can use exact multiplicative-calibration columns.
The joint calculation also varies the galaxy biases and uses its own Fisher matrix.

### Running the FoM checks <a name="fom_running"></a>

Run from the main `Cocoa/` directory with the Cocoa environment activated.

**Step 1:** Set four OpenMP threads and one BLAS thread per rank.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores \
        OPENBLAS_NUM_THREADS=1 \
          OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores \
        OPENBLAS_NUM_THREADS=1 \
          OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step 2:** Reproduce the shear forecast at the Evaluate fiducial.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py projects/roman_kl/tests/check_fom_convergence.py --mpi \
        --probe shear --output projects/roman_kl/chains/fom_ladder/shear

- macOS (arm)

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/roman_kl/tests/check_fom_convergence.py --mpi \
        --probe shear --output projects/roman_kl/chains/fom_ladder/shear

**Step 3:** Reproduce the 3×2pt forecast with the same short global ladder.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py projects/roman_kl/tests/check_fom_convergence.py --mpi \
        --probe 3x2pt \
        --output projects/roman_kl/chains/fom_ladder/3x2pt

- macOS (arm)

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/roman_kl/tests/check_fom_convergence.py --mpi \
        --probe 3x2pt \
        --output projects/roman_kl/chains/fom_ladder/3x2pt

Each run writes its derivative controls, selected columns and estimates
to `fisher/fom_accuracy.tsv` and the accompanying settings files.

The [forecast notebook](../../EXAMPLE_EVALUATE1.ipynb) evaluates the 27-parameter
cosmic-shear case. Its dark-energy columns use physical $`w_0,w_a`$. The 3×2pt command runs the 37-parameter joint forecast, whose sampled dark-energy coordinates
are $`w_0,w_0+w_a`$.

## Appendix <a name="appendix"></a>



## :interrobang: FAQ: What does this project's snapshot hold? <a name="frozen_copy"></a>

The snapshot-protection mechanism is described in
[the shared checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen).
Each `frozen_config_*.py` stores a complete resolved Cobaya configuration
and evaluation point. The YAML copies are for inspecting differences
from the live examples.

| Saved files under `frozen/` | Purpose |
| --- | --- |
| `frozen_config_example1.py`, `frozen_config_example2.py`, `frozen_config_example2_2x2pt.py` | Cosmic shear, 3×2pt and 2×2pt regressions |
| `frozen_config_emul2_example1.py`, `frozen_config_emul2_example2.py` | Hybrid-emulator shear and 3×2pt regressions |
| `data/` | Observed vectors, covariance, redshift distributions, masks and generated TATT and feedback vectors |
| `reference_chi2.json` | Reference fit χ² by model and variant |
| `nmodels_example2.npz`, `nmodels_focused_example2.npz` | Refined vectors and precision for [50 prior and 25 focused points](#nmodels_check) |
| `EXAMPLE_EVALUATE{1,2}.yaml`, `EXAMPLE_EMUL2_EVALUATE{1,2}.yaml` | Copies of the four example YAMLs |

The TATT shear and joint variants use the synthetic vectors in
`frozen/data/tatt_roman_kl_shear.dataset` and
`frozen/data/tatt_roman_kl_3x2.dataset`, respectively.
[Why the TATT vector is generated](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen).

## :interrobang: FAQ: How can maintainers refresh the snapshot? <a name="refreeze"></a>

A deliberate change to the data vectors, n(z), covariance, examples,
or likelihood defaults requires a re-freeze. The `_meta` block of
`frozen/reference_chi2.json` records when the current references were
generated.

From the [activated Cocoa directory](#run_tests):

**Step 1:** Rebuild the snapshot.

    python ./projects/roman_kl/tests/generate_frozen_reference.py --overwrite

It deletes and rebuilds `frozen/` from the current project, prints one
reference $\chi^2$ per configuration and variant (eight values), and
rewrites the manifest. This step does not write the baryonic-feedback
vectors of `test_matter_power.py`, and it keeps the stored vectors of the
[N-random-models check](#nmodels_check). Regenerate the [two reference
archives](#nmodels_running) when their refined settings or input coordinates change. E5 reads its benchmark and joint point tables
from the separate `tests/fisher_reference/` directories.

**Step 2:** Write the baryonic-feedback vectors.

    python ./projects/roman_kl/tests/generate_frozen_reference.py --baryons

It evaluates each feedback method once, writes its vector and dataset
file under `frozen/data/`, and re-pins the manifest. Review the
printed $\chi^2$ values of both steps before committing: they become
the new references the tests compare against.
