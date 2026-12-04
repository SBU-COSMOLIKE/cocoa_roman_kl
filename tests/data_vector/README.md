# Data-vector and likelihood tests

Roman kinematic lensing measures Fourier band powers. Start with the [test
environment](#run_tests). Frozen checks reproduce individual predictions; the
parameter-space checks compare two predictions at the same cosmological and
nuisance coordinates using the full masked covariance.

# Table of contents

1. [Running the tests](#run_tests)
2. [The tests](#the_tests)
    1. [CAMB settings of the checks](#camb_baseline)
    2. [The CFASTPT vs FASTPT comparison](#cfastpt_fastpt)
    3. [HMCode2020 and EuclidEmulator2](#halofit_ee2)
    4. [The EE2 modification tests](#ee2_tests)
    5. [Advisory checks](#advisory_checks)
    6. [Scale-cut diagnostics](#scale_cut_diagnostics)
    7. [Native integration accuracy](#native_integration_accuracy)
        1. [Cosmologies and nuisance parameters](#native_integration_points)
        2. [Broad-prior stress points](#native_integration_selection)
        3. [Shear refinement for postprocessing](#native_integration_results)
        4. [Running the native integration check](#native_integration_running)
    8. [Accuracy checks](#accuracy_checks)
    9. [The N-random-models check](#nmodels_check)
        1. [Running the N-random-models check](#nmodels_running)
        2. [How the points are drawn](#nmodels_draw)
        3. [The N-random-models figure](#nmodels_figure)
        4. [Measured N-random-models results](#nmodels_results)
    10. [Baryonic feedback checks](#baryon_checks)
    11. [The photo-z convention checks](#photoz_conventions)
    12. [The non-Limber checks](#nonlimber_checks)
    13. [Cache consistency across parameter and setting changes](#cache_ladder)
    14. [The non-Limber early-exit tolerance checks](#nonlimber_tolerance)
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

**Step :one:** Load Cocoa.

```bash
source start_cocoa.sh
```

**Step :two:** Set four OpenMP threads and one BLAS thread.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :three:** Run the data-vector tests.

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

## The tests <a name="the_tests"></a>

The frozen examples cover cosmic shear, galaxy clustering and galaxy–shear
correlations. The ten source bins give 55 shear pairs. Each pair has 20 band
powers; the shear example has 1,100 entries. The full example adds 45 galaxy–shear
and ten clustering pairs, for 2,200 entries.

**Step :one:** Run the reference and repeated-evaluation checks.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_examples.py
```

Read the reported reference and recomputed fit statistics at identical parameters.
A failure after intervening parameter changes calls for the [cache
checks](#cache_ladder). A newly generated reference requires independent validation
before it replaces an earlier one.

### CAMB settings of the checks <a name="camb_baseline"></a>

The MCMC CAMB configuration uses HMCode2020, one massive neutrino of 0.06 eV and
effective neutrino number 3.046. The refined accuracy comparison increases the
transfer sampling and cutoff together. [Shear
settings](../../EXAMPLE_EVALUATE1.yaml) · [Joint
settings](../../EXAMPLE_EVALUATE2.yaml)

| CAMB control | MCMC baseline | Refined comparison |
|---|---:|---:|
| `AccuracyBoost` | 1.05 | 2 |
| `k_per_logint` | 10 | 50 |
| Requested `kmax` (Mpc⁻¹) | 10 | 50 |

The shear class uses integration level 0 and radial multiplier 1. The galaxy
joint examples override the class with level 1 and radial multiplier 4. Galaxy
clustering uses SVD rank 2 to cap 4000. Galaxy–shear uses FKEM to cap 225.
The radial integrals extend to redshift 4.5.

### The CFASTPT vs FASTPT comparison <a name="cfastpt_fastpt"></a>

[**Mechanism.**](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_fastpt)
CFASTPT and FAST-PT compute the TATT intrinsic-alignment terms for the same cosmic
shear, 3×2pt and 2×2pt inputs. The sampled second- and third-order galaxy-bias
amplitudes are fixed at zero in these frozen tests. For 2×2pt the alignment
response enters through galaxy–shear correlations.

**Step :one:** Compare all three probes at the saved settings.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_matter_power.py::TestCfastptVsFastptSweep
```

The table gives the largest full prediction distance among 30 matched points for
each TATT probe. At boost 1 every point met the 0.2 limit.

| Probe | FAST-PT boost 1 vs CFASTPT | FAST-PT boost 2 vs CFASTPT |
|---|---:|---:|
| Cosmic shear | 0.19 | 0.18 |
| Full 3×2pt | 0.18 | 0.17 |
| Clustering and galaxy–shear | 1.2 × 10⁻⁵ | 1.1 × 10⁻⁵ |

#### Accuracy of the FAST-PT grids <a name="fastpt_minimum"></a>

The output table and the internal convolution grid control different
interpolations. Holding cosmology fixed separates this sensitivity from changes in
matter power. The 0.2 target measures the numerical effect of replacing the loop-power calculation.

**Step :one:** Repeat with the higher numerical settings.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_matter_power.py::TestCfastptVsFastptSweep --high=1
```

### HMCode2020 and EuclidEmulator2 <a name="halofit_ee2"></a>

[**Mechanism.**](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_halofit_ee2)
At ten fixed cosmologies, compare gravity-only HMCode2020 and its feedback variant
($`\log_{10}(T_{\rm AGN}/\mathrm{K})=7.7`$) with EuclidEmulator2. Each comparison uses the same band-power mask and covariance. The checks require finite, nonnegative
distances; their sizes measure how much the choice of matter-power model changes
the forecast.

**Step :one:** Compute the cosmic-shear and 3×2pt comparisons.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_matter_power.py::TestHalofitVsEE2
```

**Step :two:** Redraw the paired tables with the frozen mask.

```bash
python projects/roman_kl/tests/data_vector/test_matter_power.py --redraw projects/roman_kl/chains/nonlinear_comparison/frozen
```

The largest HMCode2020–EE2 distance among the ten cosmologies is
$`5.1\times10^2`$ for shear and $`3.3\times10^3`$ for 3×2pt. With feedback,
the maxima are $`4.4\times10^3`$ and $`1.6\times10^4`$, respectively.
These express differences between matter-power models in the survey covariance.

The rows show shear and 3×2pt. The columns show the same ten distances against
matter density, spectral tilt and primordial amplitude. The command reads
`nonlinear_example1.txt` and `nonlinear_example2.txt` and writes
`hmcode2020_vs_ee2.png` and a PDF alongside them.

![HMCode2020 distances from EE2 at ten Roman KL cosmologies, for shear and 3×2pt](figures/hmcode2020_vs_ee2.png)

[Shear values](figures/nonlinear_example1.txt) · [3×2pt
values](figures/nonlinear_example2.txt).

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
| Cosmic shear $`C_\ell^{ss}`$ | `integration_accuracy_ss` | 1 | 1 |
| Galaxy–galaxy lensing $`C_\ell^{gs}`$ | `integration_accuracy_gs` | 1 | 1 |
| Galaxy clustering $`C_\ell^{gg}`$ | `integration_accuracy_gg` | 1 | 1 |

The reference uses level 7, where each of the three rules reaches its
cap of 8192 nodes, so its multipliers of 1 do not mean fewer nodes.

The shipped global levels are 0 for cosmic shear and 1 for the joint
3×2pt examples; all local multipliers are 1. The non-Limber radial boost
and SVD rank are separate controls, described in the
[non-Limber checks](#nonlimber_checks).

#### Cosmologies and nuisance parameters <a name="native_integration_points"></a>

Each NLA Fisher forecast supplies 25 focused CPL draws. They vary all 27
sampled cosmological and nuisance coordinates for shear, or all 37 for
3×2pt, retaining their forecast correlations. The TATT test evaluates the
same points with its three additional alignment parameters fixed to the
values in `TATT_POINT`. It tests sensitivity to that choice of alignments.
The contours come from the NLA forecast.
All four comparisons passed at every focused draw. Against integration
level 7, the largest shear distances were
[$`4.4\times10^{-4}`$ for NLA](figures/focused_shear_nla.txt) and
[0.12 for TATT](figures/focused_shear_tatt.txt). For 3×2pt they were
[$`1.9\times10^{-4}`$ for NLA](figures/focused_3x2pt_nla.txt) and
[0.040 for TATT](figures/focused_3x2pt_tatt.txt).

#### Broad-prior stress points <a name="native_integration_selection"></a>

The six broad stress comparisons cover shear, 2×2pt and 3×2pt with NLA and TATT. At
each point they rank the largest galaxy-bin amplitude ratio
$`\max_i[(A_s/A_{s,\mathrm{fid}})(b_i/b_{i,\mathrm{fid}})^2]`$. They take the ten
highest-ranked points from the named 50-point table and hold CAMB fixed. Each
candidate is compared with integration level 7 using identical coordinates. The
same saved draws are reused for every candidate.

#### Shear refinement for postprocessing <a name="native_integration_results"></a>

A local multiplier can increase the node count for shear, galaxy–shear or
clustering while leaving the other integrals at their MCMC settings. Use the
measured distances at the demanding points to identify postprocessing candidates. A
miss in the broad prior alone does not establish that the MCMC settings need to
change.

The final YAML rows in the scan output show class defaults. The joint MCMC
example overrides the class level 0 with level 1 and unit local multipliers.
This setting reached a maximum $`\Delta\chi^2`$ of 0.0020 for NLA and 10 for TATT on
these ten broad points. Moving to level 0 slowed the joint NLA calculation
by 7.7% and reduced the joint TATT time by only 2.3%. Level 2 with unit
multipliers passed all 60 stress comparisons, with a maximum of 0.17.
This refines the line-of-sight quadrature; radial boost 8 separately
refines the non-Limber radial grid when reweighting chains.

Each upper-panel marker is the **largest error among ten selected broad-prior
stress points**, relative to integration level 7. A marker above the dashed
$`\Delta\chi^2=0.2`$ line means at least one point fails, not that every point
fails. These are separate from the Fisher-focused MCMC checks.

**Conclusion.** Level 2 with unit local multipliers passes all six probe/alignment
combinations at all ten stress points; the largest distance is 0.17. The gray
band marks this passing postprocessing candidate. The separate focused tests
support the cheaper MCMC baseline; this tail result does not require raising it.

<img src="figures/native_integration_candidates.png" width="900" alt="Roman KL: worst broad-prior integration errors and runtime relative to level 7">

The lower panel shows the percentage change in mean CosmoLike evaluation time from
each probe and alignment model’s level-7 reference. Zero means equal time and
negative values are faster.

[Six-family maxima and timings](figures/native_integration_selection.txt) ·
[Joint TATT values at each cosmology](figures/native_integration_3x2pt_tatt.txt).

#### Running the native integration check <a name="native_integration_running"></a>

**Step :one:** Set eight native threads for the comparison, keeping BLAS at one.

```bash
export COCOA_TEST_OMP_THREADS=8 OMP_NUM_THREADS=8 OMP_THREAD_LIMIT=8
```

**Step :two:** Run the six-family broad comparison.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_accuracy.py::TestNativeIntegrationAccuracy
```

**Step :three:** Redraw its figure directly from the published family tables.

```bash
python projects/roman_kl/tests/data_vector/test_accuracy.py --redraw-native projects/roman_kl/tests/data_vector/figures
```

**Step :four:** Check the MCMC quadrature against level 7 on each probe's
25 full Fisher draws.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_accuracy.py -k focused_native_accuracy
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

**Step :one:** Run the fiducial checks.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_accuracy.py::TestAccuracyAdvisory -k 'not nmodels'
```

**Step :two:** Confirm that the native setup accepts valid integration levels and
rejects values outside its range.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_accuracy.py::TestAccuracyBoundaries
```

A rejected case passes only when its process exits with the expected diagnostic. To
diagnose one broad point, use four OpenMP threads and one BLAS thread as in
[Running the tests](#run_tests). Seed 140 selects a broad draw with $`\Delta\chi^2=0.93`$ in
the [combined numerical-accuracy check](#nmodels_results). Inspect
the selected controls before timing.

**Step :three:** Check the parameter point and controls without building models.

```bash
python projects/roman_kl/tests/data_vector/test_accuracy.py diagnose --seed 140 --dry-run
```

**Step :four:** Measure errors against the common refined vector and time ten
changing points after warm-up.

```bash
python projects/roman_kl/tests/data_vector/test_accuracy.py diagnose --seed 140 --output /tmp/roman_kl_accuracy
```

**Step :five:** Redraw the figure from the saved scores and timings.

```bash
python projects/roman_kl/tests/data_vector/test_accuracy.py diagnose --replot projects/roman_kl/tests/data_vector/figures/accuracy_diagnostic
```

![Accuracy and relative evaluation cost of single-control changes at Roman KL broad draw 140](figures/accuracy_diagnostic/accuracy_cost.png)

Every cross exceeds the $`\Delta\chi^2<0.2`$ target at this broad draw.
Raising CosmoLike’s Boltzmann cutoff to 40 gives the smallest distance, 0.62.
The gray reference has zero distance by definition. A combination of changes
would need its own check at this point. The other panels compare mean time
with the refined reference for CAMB + CosmoLike and for CosmoLike alone.
Negative values are faster. Each mean uses ten changing cosmology and nuisance
points after warm-up at four OpenMP threads and one BLAS thread.
[Scores and timings](figures/accuracy_diagnostic/diagnostic.json) ·
[Prediction vectors](figures/accuracy_diagnostic/vectors.npz).

For a different dark-energy model, supply its survey
CAMB YAML using `--config`, all of its sampled coordinates using `--point`, and ten
matching rows using `--timing-points`. A new physical model requires its own
comparison predictions.

### The N-random-models check <a name="nmodels_check"></a>

[**Mechanism.**](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_nmodels)
Carry the MCMC settings from the [fiducial comparison](#accuracy_checks) into the
full 3×2pt model. The fiducial checks read the saved configuration; the
parameter-space comparison resolves the [live
example](../../EXAMPLE_EVALUATE2.yaml) and its
[class](../../likelihood/combo_3x2pt.yaml), including the example’s level-1
override. The high-resolution reference is generated separately. Each pair of mean
vectors shares the same physical inputs and survey covariance.

#### Running the N-random-models check <a name="nmodels_running"></a>

**Step :one:** Reuse the 50 saved broad scores and evaluate the 25 focused draws.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_accuracy.py -k nmodels_focused
```

If the point table or resolved settings differ from their stored hashes, check the
model inputs and [regenerate the affected reference](#refreeze) before interpreting
a numerical difference.

#### How the points are drawn <a name="nmodels_draw"></a>

The named [50-point table](../nmodels_points_example2.npz) contains 35 sampled
coordinates of the joint fixed-dark-energy model. It retains 31 draws satisfying
the analysis priors and uses 19 replacements. Each draw satisfies the ten-bin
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

The parameter-space plot places each covariance-weighted prediction distance
against matter density and primordial amplitude weighted by galaxy bias. Use the
group markers to distinguish the 50 broad draws from the 25 conditional Fisher
draws. All 35 cosmological and nuisance coordinates vary in both groups. Each focused
draw must give a prediction distance below 0.2. The contours show the
68% and 95% projections in matter density and primordial amplitude of the
[conditional Fisher forecast](../fisher_reference/3x2pt/lcdm_accuracy_contours.json).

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

The accuracy checks vary numerical controls within each feedback prescription. The
drift checks use the same settings as the stored prediction and test
reproducibility. Both use fixed physical inputs for each prescription.

**Step :one:** Measure the feedback models’ sensitivity to numerical refinement.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_matter_power.py::TestBaryonAccuracyAdvisory
```

**Step :two:** Compare their predictions with the stored vectors.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_matter_power.py::TestBaryonDrift
```

Different feedback models have different physical predictions. Interpret a drift as
a change within the **same** model and settings.

### The photo-z convention checks (`test_photoz_conventions.py`) <a name="photoz_conventions"></a>

Changing the histogram coordinate from its lower cell edge to its midpoint shifts
the redshift assigned to each row. The other comparisons keep that coordinate fixed
and change the interpolation. With the same shear mask, changing to midpoints
gives $`\Delta\chi^2=2.2`$ relative to lower edges and cubic interpolation.
At fixed lower edges, linear interpolation gives $`1.9\times10^{-5}`$ and
Steffen interpolation gives $`1.4\times10^{-6}`$.

**Step :one:** Test the convention changes and restoration of the default.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_photoz_conventions.py
```

**Step :two:** Check the redshift curves and bin means after a change and an exact return.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_nz_cache_roundtrip.py
```

**Step :three:** Generate both figures from four frozen shear-model evaluations.

```bash
python projects/roman_kl/tests/data_vector/generate_photoz_convention_figure.py --output-dir /tmp/roman_kl_photoz
```

The generator writes `photoz_zmid_dcl.png` and `photoz_interp_dcl.png` in
`/tmp/roman_kl_photoz`. Recreating these images evaluates the models again. The
ratio divides the change by the default band power; a large ratio near a zero
crossing can represent a small absolute difference.

![Roman KL shear band-power change when redshifts are assigned at the cell midpoint](photoz_zmid_dcl.png)

![Roman KL shear band-power changes for alternative redshift interpolation schemes](photoz_interp_dcl.png)

### The non-Limber checks <a name="nonlimber_checks"></a>

[**Mechanism.**](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_nonlimber)
The joint sampling examples project clustering with SVD rank 2 to cap
4000 using radial boost 4. Galaxy–shear keeps FKEM to cap 225 in every
sampling and postprocessing comparison. Rank counts separable terms in
$`\sqrt{P_g(k,z)}`$ per lens bin. The clustering cap selects the multipoles
where those terms are projected. All 20 measured band centers lie below
4000. At the frozen NLA fiducial, switching the clustering spectrum to
Limber gives $`\Delta\chi^2=47`$; switching to FKEM with cap 225 gives
0.43. Both tests verify an exact return to SVD and unchanged shear and
galaxy–shear blocks.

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


**Step :one:** Reevaluate the archived coordinates with the six clustering caps.

```bash
python projects/roman_kl/tests/data_vector/nonlimber_settings_scan.py --clustering-caps --archived-points projects/roman_kl/tests/data_vector/figures/nonlimber_clustering_caps.npz --output /tmp/roman_kl_clustering_caps.npz
```

**Step :two:** Redraw the six-cap comparison from saved scores.

```bash
python projects/roman_kl/tests/data_vector/nonlimber_settings_scan.py --redraw-engine-caps projects/roman_kl/tests/data_vector/figures/nonlimber_clustering_caps.npz --output /tmp/roman_kl_clustering_caps.png
```

The [four-cap comparison](figures/nonlimber_engine_caps.png) changes the
clustering and galaxy–shear caps together. Its [saved vectors and scores](figures/nonlimber_engine_caps.npz)
contain both diagonal-block contributions and their signed covariance cross term.

**Step :three:** Reproduce that matched-cap comparison at the same archived points.

```bash
python projects/roman_kl/tests/data_vector/nonlimber_settings_scan.py --engine-caps --archived-points projects/roman_kl/tests/data_vector/figures/nonlimber_engine_caps.npz --output /tmp/roman_kl_engine_caps.npz
```

#### Clustering settings for sampling and reweighting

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
FKEM comparisons separately.

**Step :one:** Evaluate the two FKEM caps and three SVD settings.

```bash
python projects/roman_kl/tests/data_vector/nonlimber_settings_scan.py --radial-ranks --archived-points projects/roman_kl/tests/data_vector/figures/nonlimber_reference_summary.npz --output /tmp/roman_kl_reference.npz
```

**Step :two:** Redraw the four-panel summary from its saved archive.

```bash
python projects/roman_kl/tests/data_vector/nonlimber_settings_scan.py --redraw-engine-caps projects/roman_kl/tests/data_vector/figures/nonlimber_reference_summary.npz --output /tmp/roman_kl_reference.png
```

**Clustering with quadratic bias.** The [separate bias study](figures/nonlimber_bias/)
adds one free quadratic density bias in each of ten lens bins, each with a flat
prior from −3 to 3. Both projection studies use ΛCDM. The 25 focused free-bias
draws come from a 45-parameter FKEM Fisher forecast at cap 600 and nonzero
quadratic bias. The 25 broad draws come from the priors. All 45 coordinates
vary together. The 35-parameter comparison above fixes all quadratic biases to zero.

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

**Step :one:** Copy the measured point bank and Fisher contours into a fresh
working directory.

```bash
cp -R projects/roman_kl/tests/data_vector/figures/nonlimber_bias /tmp/roman_kl_free_bias
```

**Step :two:** Compare FKEM and SVD at clustering cap 4000 with the same
galaxy–shear prediction at 225.

```bash
python projects/roman_kl/tests/data_vector/test_nonlimber.py --bias-study all-gg --output /tmp/roman_kl_free_bias
```

**Step :three:** Redraw the saved FKEM–SVD comparison.

```bash
python projects/roman_kl/tests/data_vector/test_nonlimber.py --bias-study redraw-all-gg --output /tmp/roman_kl_free_bias
```

#### Reweighting a Roman KL joint chain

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

### Cache consistency across parameter and setting changes <a name="cache_ladder"></a>

[**Mechanism.**](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_sequences)
A fresh model provides the reference for a state reached after varying parameters
or settings in one process. The NLA and TATT cases reverse the order of the sector
changes. The setting cases also exercise changes to a loaded data layout. An unsafe
change passes only when the process returns the expected failure status and
diagnostic.

**Step :one:** List the available test names.

```bash
python -m pytest --collect-only -q projects/roman_kl/tests/data_vector/test_cache_consistency.py
```

**Step :two:** Run all cache checks in the file.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_cache_consistency.py
```

Run a subset with one of these selectors.

**Parameter sequences**

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_cache_consistency.py::TestCacheConsistency
```

**Setting changes**

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_cache_consistency.py::TestSettingSequences
```

**A single NLA sequence**

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_cache_consistency.py::TestCacheConsistency::test_cache_consistency_nla
```

### The non-Limber early-exit tolerance checks <a name="nonlimber_tolerance"></a>

Fourier band powers do not use the real-space multipole-block stopping rule. The
configured clustering and galaxy–shear tolerances are 0.002 and 0.01; changing them
alone must leave these Fourier predictions bitwise unchanged. The derivative tests
explicitly disable both exits.

**Step :one:** Run the independent tolerance, stencil and return-to-baseline checks.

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

At each saved survey point, evaluate an EMUL2 model and an independent CAMB model.
Both use the same nuisance parameters, MCMC numerical controls and retained-bin
precision. If their means differ by $`\delta d`$, their distance is
$`\Delta\chi^2=\delta d^{\mathrm{T}}C^{-1}\delta d`$. The focused target is below
0.2. Report broad-prior misses, nonfinite rows and support exclusions separately.

### Analysis and emulator bounds <a name="emulator_training_range"></a>

Intersect the live example’s own priors with $`0.89\le n_s\le1.04`$ and
$`\Omega_m<0.475`$. The hybrid background networks also restrict $`w_0\ge-1.35`$,
$`w_0+w_a\le-0.7`$ and $`\Omega_bh^2<0.035`$. The matched matter-power test accepts
a CAMB $`\sigma_8`$ between 0.6 and 1.0. A point satisfying coordinate limits can
still have a large prediction error. [EMUL2
configurations](../../EXAMPLE_EMUL2_EVALUATE3.yaml)

### Saved comparison figures <a name="emulator_figures"></a>

All 50 paired predictions per probe were finite. The table counts the
draws below 0.2 and gives the median and maximum prediction distance.

| Probe and CPL sample | Below 0.2 | Median Δχ² | Maximum Δχ² |
| --- | ---: | ---: | ---: |
| Shear, broad | 5/25 | 0.39 | 12 |
| Shear, focused | 12/25 | 0.21 | 1.4 |
| 3×2pt, broad | 0/25 | 31 | 1.0 × 10³ |
| 3×2pt, focused | 0/25 | 1.2 | 5.4 |

The 68% and 95% contours show marginalized parameter pairs from the
matching bounded Fisher forecast. With these settings, EMUL2 misses
the 3×2pt target even inside the sampled forecast region. Reweight
EMUL2 chains with CAMB before reporting constraints.

![Roman KL shear EMUL2 prediction distances from CAMB](figures/emulator_precision.png)

![Roman KL joint EMUL2 prediction distances from CAMB](figures/emulator_precision_3x2pt.png)

[Prediction scores and input hashes](figures/emulator_precision.json).

### Benchmarks and the physics guard <a name="emulator_benchmarks"></a>

The [benchmark directory](../fisher_reference/) stores the CAMB configuration,
parameter ordering, Fisher provenance and comparison points. Shear and full 3×2pt
require separate masks and Fisher matrices. Each CPL probe has 25 broad-prior and
25 focused draws. All 27 shear or 37 joint cosmology and nuisance coordinates vary
together. The joint emulator comparison requires draws inside its training
support. The [25 joint focused draws](../fisher_reference/3x2pt/focused_25_emulator.txt)
retain 24 rows of the joint native bank and use the next eligible weighted
Fisher draw for the remaining row. Both routes receive identical coordinates.
[Draw selection](../fisher_reference/3x2pt/focused_25_emulator_provenance.json)
records the excluded row and the model limit. A physics mismatch against the
specified source or saved reference stops startup.

### Running the comparison <a name="emulator_running"></a>

**Step :one:** Evaluate the shear pairs and save every measured distance.

```bash
python projects/roman_kl/tests/compare_emulator_camb.py --probe shear --limit 0.2 --advisory --output projects/roman_kl/chains/emulator_accuracy_shear
```

**Step :two:** Evaluate the joint pairs in their own output directory.

```bash
python projects/roman_kl/tests/compare_emulator_camb.py --probe 3x2pt --limit 0.2 --advisory --output projects/roman_kl/chains/emulator_accuracy_3x2pt
```

Read `summary.txt`, `points.txt` and `distances.txt` together. Advisory execution
retains large differences in the record. A missing prediction, an unsupported point
and a finite distance above threshold have different meanings.

### Plot a saved comparison <a name="emulator_plot"></a>

**Step :one:** Redraw a saved comparison. Use the output directory of the corresponding probe.

```bash
python projects/roman_kl/tests/compare_emulator_camb.py --probe 3x2pt --plot-only projects/roman_kl/chains/emulator_accuracy_3x2pt
```

This reuses saved points, distances and contours without evaluating either model.

### Regenerating the saved reference <a name="fisher_reference_regeneration"></a>

**Step :one:** Generate a candidate shear reference from its CAMB benchmark.

```bash
python projects/roman_kl/tests/check_fom_convergence.py --probe shear --save-fisher-contours --output projects/roman_kl/chains/calibration_shear
```

**Step :two:** Generate the joint reference with all ten lens biases.

```bash
python projects/roman_kl/tests/check_fom_convergence.py --probe 3x2pt --save-fisher-contours --output projects/roman_kl/chains/calibration_3x2pt
```

Check the physical center, sampled nuisance parameters, mask, priors and effective
numerical settings before installing the calibration. A full joint covariance is
required to select full joint focused points.

## FoM convergence <a name="fom-convergence"></a>

A CAMB-only forecast tests how much residual numerical variation can change the
estimated area of a parameter ellipse. The baseline uses the survey’s actual MCMC
controls with both early exits disabled, including at the first stencil. Each
higher stage recomputes selected derivative columns only.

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

The figure of merit for a parameter pair is the inverse square root of the
determinant of its marginalized 2×2 covariance. A smaller forecast ellipse gives a
larger FoM. At $`w_0=-1, w_a=0`$ the same full matrix supplies the dark-energy
ellipse, the amplitude–matter-density ellipse with dark energy marginalized, and
that ellipse with dark energy fixed.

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

A five-point derivative uses a step of 2.5% of a nonzero fiducial or one tenth of
the proposal width at zero, limited by room inside the priors. The shear-only
calculation can use exact multiplicative-calibration columns. Other sampled
parameters need numerical stencils. The joint calculation includes galaxy biases,
so its full baseline cannot be taken from the shear forecast.

### Running the FoM checks <a name="fom_running"></a>

**Step :one:** Run a fresh shear forecast in its own output folder.

```bash
python projects/roman_kl/tests/check_fom_convergence.py --probe shear --output projects/roman_kl/chains/fom_shear
```

**Step :two:** Run the joint forecast separately.

```bash
python projects/roman_kl/tests/check_fom_convergence.py --probe 3x2pt --output projects/roman_kl/chains/fom_3x2pt
```

Read `fisher/fom_accuracy.tsv`, the measured and omitted columns, and the numerical
settings for each stage. The global screen needs neither a second full matrix at
higher settings nor a step-halving study.

The [forecast notebook](../../EXAMPLE_EVALUATE1.ipynb) evaluates the 27-parameter
cosmic-shear case. Its dark-energy columns use physical $`w_0,w_a`$. The second
command runs the 37-parameter joint forecast, whose sampled dark-energy coordinates
are $`w_0,w_0+w_a`$.

## Appendix <a name="appendix"></a>



## :interrobang: FAQ: What does this project's snapshot hold? <a name="frozen_copy"></a>

[**Mechanism.**](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen)
[Frozen configurations](../frozen/) contain the exact evaluation point and resolved
Cobaya settings. The snapshot includes its own copies of survey vectors,
covariance, redshift distributions and masks. The manifest detects drift before the
likelihood runs. The parameter tables used for new numerical comparisons are
separate inputs. Trained EMUL2 network files come from the installed emulator data.

## :interrobang: FAQ: How can maintainers refresh the snapshot? <a name="refreeze"></a>

**Step :one:** Verify the intended model and preserve the current reference before replacing it.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_examples.py
```

**Step :two:** Regenerate the frozen configurations, fiducial vectors and fit statistics.

```bash
python projects/roman_kl/tests/generate_frozen_reference.py --overwrite
```

**Step :three:** Regenerate the baryonic feedback predictions.

```bash
python projects/roman_kl/tests/generate_frozen_reference.py --baryons
```

**Step :four:** Regenerate the broad-point high-resolution predictions after a
change to their input points or configuration.

```bash
python projects/roman_kl/tests/generate_frozen_reference.py --nmodels example2
```

**Step :five:** Evaluate the 50 broad MCMC predictions against the regenerated
reference and verify their scores.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_accuracy.py::TestAccuracyAdvisory::test_ax99_nmodels
```

**Step :six:** Regenerate the refined predictions for the 25 conditional Fisher
draws once their saved input reflects the current Fisher and broad-score files.

```bash
python projects/roman_kl/tests/generate_frozen_reference.py --nmodels-focused example2
```

The combined test reuses the 50 measured scores and evaluates the 25 additional
MCMC predictions. Check the provenance of both archives and the focused
prediction distances before accepting a changed reference.
