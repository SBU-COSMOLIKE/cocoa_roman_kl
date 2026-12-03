"""Profile one parameter of a roman_kl hybrid example.

A hybrid example (use_emulator: 2 in the likelihood block) replaces
the Boltzmann code CAMB with trained emulators, neural networks that
predict the expansion history and the matter power spectra from the
cosmological parameters; cosmolike still computes the survey's
angular power spectra.

Example 3 is the 3x2pt likelihood (roman_kl.combo_3x2pt: cosmic shear,
galaxy-galaxy lensing and galaxy clustering) of
EXAMPLE_EMUL2_EVALUATE3.yaml, with w0wa dark energy: w and
w0pwa = w0 + wa are sampled.

This file is a thin entry point: run() of
external_modules/code/cosmolike_core/cocoa_hybrid_sampling.py does
the work, and that module's docstring explains the method and every
command-line option.

mode="profile" fixes one sampled parameter (--profile) at each value
of a grid centered on a saved minimum (--minfile, the JSON record of
an EXAMPLE_EMUL2_MINIMIZE run of the same example) and minimizes
-2 log posterior over the other parameters at every grid value; the
curve of these minima against the fixed value is the profile.

To run (from the Cocoa/ folder, cocoa environment active,
start_cocoa.sh sourced), first a check that evaluates the yaml's
fiducial point (the parameter values of its sampler.evaluate.override
block) and stops, then a run on two MPI processes (mpirun
starts two copies of this script that share the work; --bind-to none
lets each copy use several cores for cosmolike's OpenMP threads):

    python ./projects/roman_kl/prof/EXAMPLE_EMUL2_PROFILE3.py --check
    mpirun -n 2 --bind-to none python ./projects/roman_kl/prof/EXAMPLE_EMUL2_PROFILE3.py
        --profile ns --minfile ./projects/roman_kl/chains/<minimize run>.json

(the second command is one shell line, broken here for width).

Results go to projects/roman_kl/chains/ (--outroot names them; an
existing record is never overwritten). The project README lists the
remaining options.
"""

from pathlib import Path
import sys

# project = the roman_kl folder: resolve() makes the path of this file
# absolute, and parents[1] climbs two folders (parents[0] is prof/,
# parents[1] is roman_kl/). core = Cocoa/external_modules/code/
# cosmolike_core, which holds cocoa_hybrid_sampling.py; putting it
# first on the import path (sys.path) lets the import below find it.
project = Path(__file__).resolve().parents[1]
core = project.parents[1]/"external_modules/code/cosmolike_core"
sys.path.insert(0, str(core))

from cocoa_hybrid_sampling import run


# __name__ equals "__main__" only when this file runs as a script, so
# importing it starts nothing
if "__main__" == __name__:
    run(
        mode="profile",
        project=project,
        example=3,
    )
