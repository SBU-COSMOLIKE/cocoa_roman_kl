"""Screen CAMB Fisher FoM sensitivity at one fixed stencil spacing.

The figure of merit (FoM) measures how tightly the forecast constrains the
dark-energy parameters w0 and wa once the nuisance parameters are
marginalized: FoM = 1/sqrt(det C), where C is the 2x2 (w0, wa) block of
the inverse Fisher matrix. Numerical noise in a derivative of the data
vector looks like extra information and can tighten a forecast
artificially. This test measures how the estimated FoM changes as the
calculation refines the derivatives.

The test computes every derivative once at the default settings, with
five-point stencils and a fixed 2.5% relative step for nonzero fiducial
values. Fourth differences of the same five predictions estimate the
noise of each derivative. Only the derivatives that dominate that noise
are recomputed at three higher accuracy settings; the FoM change between
successive settings is estimated from the default Fisher matrix plus the
measured noise. The test passes when the estimated change from Highest
to Highest+1 is below 1%. CAMB computes every prediction; the
candidate emulator is never evaluated.

A change of 1% or more on the last step fails that target. The estimates
cover the selected columns. The unmeasured columns may add further noise.
The run writes fisher/fom_accuracy.tsv and the effective CAMB and native
settings at each stage.

From activated Cocoa, choose --probe shear or --probe 3x2pt. The default
four-stage screen starts at the benchmark's MCMC settings and disables both
early exits for every derivative. Native global boosts are 1, 2, 3 and 4.
The integration levels are 0, 1, 2 and 3 for shear and 1, 2, 3 and 4 for
3x2pt. The radial multiplier stays at 1 for shear and 4 for 3x2pt. The
joint forecast uses FKEM through its cap of 225 for galaxy–shear and SVD
with two terms and cap 4000 for all retained galaxy-clustering bands.
For example:

    mpirun -n 2 --bind-to none python -m mpi4py \
      projects/roman_kl/tests/check_fom_convergence.py --probe 3x2pt --mpi

One full CPL Fisher matrix at w0 = -1, wa = 0 supplies the w0–wa and
As–Omega_m forecasts and the As–Omega_m forecast with dark energy fixed.
Only selected columns are recomputed at the three higher stages.
The explicitly named --ladder alternatives perform separate radial studies.
"""

from compare_emulator_camb import main

# Joint accuracy ladders for --ladder, the same as those of DES Y6
# (projects/des_y6/tests/check_fom_convergence.py). Each rung is a pair
# of control dictionaries, CosmoLike then CAMB, applied to the ordinary
# settings of the YAML; the last two rungs decide the pass. "joint"
# raises every control together (cosmic shear); "radial_then_joint"
# first raises only the non-Limber radial grid (rungs 1-2), then climbs
# "joint" (rungs 3-5), for probes with galaxy clustering.
JOINT_LADDER = [
    (
        {
            "accuracyboost": 2.0,
            "integration_accuracy": 1,
            "nonlimber_accuracyboost": 16,
        },
        {"AccuracyBoost": 2.0, "k_per_logint": 50},
    ),
    (
        {
            "accuracyboost": 3.0,
            "integration_accuracy": 2,
            "nonlimber_accuracyboost": 32,
        },
        {"AccuracyBoost": 3.0, "k_per_logint": 75},
    ),
    (
        {
            "accuracyboost": 4.0,
            "integration_accuracy": 3,
            "nonlimber_accuracyboost": 64,
        },
        {"AccuracyBoost": 4.0, "k_per_logint": 100},
    ),
]
LADDERS = {
    "joint": JOINT_LADDER,
    "radial_then_joint": [
        ({"nonlimber_accuracyboost": 16}, {}),
        ({"nonlimber_accuracyboost": 32}, {}),
    ] + JOINT_LADDER,
}


if "__main__" == __name__:
    main(fisher=True, ladders=LADDERS)
