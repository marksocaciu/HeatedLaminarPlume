# Plume direct-solve campaign

`local-files.csv` inventories the solver checkout, the local Plume project mirror,
the Thesis directory, and the visualization workspace. It includes ignored and
hidden files and ZIP member names, with Git internals and this generated campaign
directory excluded. The visualization workspace was empty at inventory time.
The Forstrom postprocessing ZIP contains profiles and diagnostics. The local
inventory found no existing solver `state.json` checkpoint files, and the
paths in `surrogate/converged.json` refer to external runs.

`plan.json` maps each planned run to its original solver case, local paper
number, domain, and output checkpoint. Deschamps–Desrayaud, Brodowicz air and
Fujii air are the first three families at each size. Fujii water and oil,
Forstrom–Sparrow and Schorr–Gebhart are extensions using existing inputs.
Use the numbered paper copies in Thesis/Reading or the Plume project mirror.
The remaining papers are indexed for setup extraction and model compatibility
review. The run definitions reuse the existing case parameters. See [paper coverage](papers.md) for the checked inputs and the boundary conditions needed to match the Deschamps benchmark.

Boxes are full width × height in cm. The mesh extends from minus to plus half
width, although the configuration stores the positive half-width as `x_max`.
The surrogate retains its existing positive-half-width normalization. Heating,
diameter and material properties come from each seed configuration. The
existing geometry places the wire at `H/10 + 11R`, so increasing height also
moves the source. Compare profiles at equal heights above the wire and check
the common region before interpreting changes as box-size effects. The legacy
enclosure boundary conditions apply throughout this campaign.

## Running and sampling on Linux

Run these commands from the updated Linux checkout with legacy FEniCS, Gmsh
and Open MPI available. Start with a fresh campaign directory for the ABE runs.

```bash
python -m surrogate.campaign plume-campaign-abe prepare
python -m surrogate.campaign plume-campaign-abe run deschamps_10x10cm \
  --formulation abe --mpi-ranks 12 --steps 6500
```

Both stages use `mpirun --use-hwthread-cpus -np 12`. The transient stage
saves a checkpoint at absolute accepted step 6500, then the runner starts
steady Newton from that checkpoint. Change `6500` to choose another handoff.
If steady Newton needs a later transient state, repeat the run command
with a higher step target and `--resume`. Reuse the same formulation.
Keep ABE and base results in separate training datasets because their
nondimensional velocities use different reference scales.

The earlier base/serial workflow remains available with these commands.

```bash
python -c 'import fenics, meshio; print(fenics.__version__)'
gmsh --version
python -m surrogate.campaign plume-campaign-linux prepare
python -m surrogate.campaign plume-campaign-linux run \
  deschamps_10x10cm brodowicz_10x10cm fujii_air_10x10cm --steps 10
```

Ten accepted transient steps are a pilot budget for a direct steady Newton
attempt. If this initial state fails to converge, increase the step target and
reuse the transient checkpoint with `--resume`. Each case has a `solve.log`.
A saved steady checkpoint and a positive Newton convergence report are
required for sampling. Before promoting a family to training, check mesh
sensitivity, flux balance and the stability of the steady branch. Preserve
paper measurements separately from simulated fields.

After reviewing the pilots, run the remaining priority cases in the listed
domain order. `--resume` also skips the completed pilots.

```bash
python -c 'import json; print(*(r["case_id"] for r in json.load(open("plume-campaign-linux/plan.json")) if r["priority"] == "initial"), sep="\n")' |
  xargs python -m surrogate.campaign plume-campaign-linux run --steps 10 --resume
python -m surrogate.campaign plume-campaign-linux registry
python -m surrogate.build_dataset --registry plume-campaign-linux/converged.json \
  --output plume-campaign-linux/fields.npz
```

The sampler exports nondimensional temperature and both velocity components,
point coordinates and physical inputs, checkpoint provenance, case ID and
family ID. Hold out entire domains for transfer tests (for example 40×40 cm)
and entire families to test transfer to new experimental setups. Pointwise
random splits put samples from the same solution on both sides. Evaluate
initial guesses by their effect on solver convergence and time to solution.
