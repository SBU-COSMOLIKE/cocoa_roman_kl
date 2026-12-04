# Tests

The Roman KL tests and optional studies are organized as follows.

- [Data-vector and likelihood checks](data_vector/README.md) cover the project
  predictions, frozen inputs and numerical diagnostics.
- [Covariance checks](covariance/README.md) cover forecast assembly and its
  documented component checks. Covariance generation must be compiled.
- <a name="optional_studies"></a>[Optional studies](studies/README.md#optional_studies)
  compare n(z) reconstructions and numerical accuracy, with plots and
  $\Delta\chi^2$ results. Run them separately from the routine tests.

The [hybrid accuracy comparison](data_vector/README.md#hybrid-emulator-accuracy-test)
evaluates full survey band powers with independent CAMB and EMUL2 providers.
Frozen regressions use stored configurations; other checks build actual Evaluate
and MCMC inputs. Run each sector in a separate Python process.

# Table of contents

1. [Running the tests](#running_tests)
2. [Checking the hybrid examples](#hybrid_example_checks)
3. [Slower numerical checks](#slower_checks)

## Running the tests <a name="running_tests"></a>

We assume Cocoa and this project are installed, the Cocoa Conda environment
is active, the shell is Bash, and the current folder is `cocoa/Cocoa/`.

The forecast references use Cocoa's CAMB installation. Check the
`PATCH_CAMB_HALOFIT_TOLERANCE` build option when comparing another installation.
A change of CAMB build can change the predicted spectra even when an example's
YAML is identical.

**Step :one:** activate Cocoa.

```bash
source start_cocoa.sh
```

**Step :two:** Use the [thread setup](data_vector/README.md#run_tests) and run the data-vector sector.

```bash
python -m pytest ./projects/roman_kl/tests/data_vector
```

**Step :three:** enable covariance generation.

```bash
unset IGNORE_COSMOLIKE_ROMAN_KL_COVARIANCE
```

**Step :four:** compile the project.

```bash
source ./projects/roman_kl/scripts/compile_roman_kl.sh
```

**Step :five:** run the covariance sector.

```bash
python -m pytest ./projects/roman_kl/tests/covariance
```

The project must be enabled in `set_installation_options.sh` before
activation. A covariance skip in a deliberately disabled build is expected;
it is not a successful covariance check. Read the sector guide to distinguish
asserted regressions from advisory accuracy reports.

Frozen configurations and inputs are protected by `manifest_sha256.json`.
Do not regenerate references to silence an unexplained failure. The sector
guides document the deliberate reference-update procedure and its limits.

## Checking the hybrid examples <a name="hybrid_example_checks"></a>

Use the activated `Cocoa/` directory, as in [Running the tests](#running_tests).

Hybrid examples can be checked without sampling:

**Step :one:** check configuration 1.

```bash
python ./projects/roman_kl/min/EXAMPLE_EMUL2_MINIMIZE1.py --check
```

**Step :two:** check configuration 2.

```bash
python ./projects/roman_kl/min/EXAMPLE_EMUL2_MINIMIZE2.py --check
```

**Step :three:** check configuration 3.

```bash
python ./projects/roman_kl/min/EXAMPLE_EMUL2_MINIMIZE3.py --check
```

## Slower numerical checks <a name="slower_checks"></a>

- [MCMC accuracy](data_vector/README.md#native_integration_accuracy)
  compares integration controls first, then checks the combined native and
  CAMB settings at a fiducial and across parameter space.
- [Non-Limber cap comparison](data_vector/README.md#nonlimber_checks)
  isolates the multipole handoff in the Fourier galaxy spectra.
- [Hybrid-emulator accuracy](data_vector/README.md#hybrid-emulator-accuracy-test)
  measures differences between complete EMUL2 and CAMB survey predictions.
- [Fisher convergence](data_vector/README.md#fom-convergence) checks
  derivatives separately using a complete baseline and selected refinements.
