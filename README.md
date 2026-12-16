# Counterfactual Explanations for Optimization Problems

This repository contains implementations and experiments for **counterfactual
explanations (CE)** in optimization problems — with a focus on *weak* and
*relative* counterfactuals and their application to power-system unit-commitment
models.

## Project Structure

```
.
├── notebooks/                 # Method notebooks, grouped by problem class
│   ├── linear/                #   LP-based CE (relative CE, weak CE, WCEP knapsack, RCEP analysis)
│   ├── integer/               #   Integer-domain weak CE (dimension-3 study)
│   ├── basbl/                 #   BASBL prototype
│   ├── mixed/                 #   NCXplain, weak CE for mixed problems, parallelized algorithm test
│   └── wcep_leftraru/         #   WCEP decarbonization planning experiments (SLURM / Leftraru)
│
├── uc_experiments/            # Unit-Commitment CE engine and experiments
│   ├── uc_pipeline.py         #   Network-UC model builders and solver
│   ├── uc_data_loader.py      #   Test-system loaders (quick_setup)
│   ├── uc_decomp_4b.py        #   DECOMP solver
│   ├── uc_branch_sandwich_4b.py, uc_master_relax_4b.py
│   ├── Data/                  #   Test systems as JSON (all model parameters)
│   ├── pipeline_results/, bs_results/, benchmark_results/   # committed results
│   └── *.slurm                #   Leftraru batch scripts
│
├── requirements.txt
└── README.md
```

Large experiment output dumps (SLURM logs, per-box JSON, `*_a05_*` campaigns) are
regenerated on the cluster and are intentionally **git-ignored** — see `.gitignore`.

## What the paper uses

This section lists the code and data behind each result of the paper. Files that are
not listed here are earlier experiments and are not used for any reported result.

**Formulation.** DECOMP solves the master problem with the strong-duality formulation of
the paper (Proposition 2). The products of line ratings and dual variables are kept exact,
and Gurobi solves the master as a nonconvex MIQCP (`NonConvex=2`). No big-M or KKT
complementarity formulation is used. The only bound of this kind is `y_bar`, the bound on
the flow duals of Assumption 2 (`uc_decomp_4b.py`). Gurobi runs with its default
feasibility and optimality tolerances and a relative MIP gap of 1e-4, so the guarantee is
epsilon-global optimality.

**Test systems.** All model parameters (units, costs, ramp rates, minimum up and down
times, lines, demand, renewable profiles) are in the JSON files under
`uc_experiments/Data/`.

| System | File | Built by |
|---|---|---|
| IEEE 14 | `ieee14_pglib.json` | `build_pglib_networks.py` |
| IEEE 39 | `ieee39_pglib.json` | `build_pglib_networks.py` |
| IEEE 57 | `ieee57_pglib.json` | `build_pglib_networks.py` |
| IEEE 118 | `ieee118_pglib.json` | `build_ieee118_pglib.py` |

The networks (topology, reactances, generator buses) follow the PGLib-OPF cases. The files
of the first submission (`ieee14_enhanced.json`, `ieee39_newengland.json`,
`ieee57_uc_matpower.json`) are kept and selected with `CE_NET=submitted`.

**Query I (unit commitment override, NCXplain).** `uc_experiments/run_ncxplain_timing.py`
with `b3_ncxplain.py`. Cost range +/-25 % (`NCX_BETA=0.25`).

**Query II (line re-rating, DECOMP).** Run from `uc_experiments/`, emissions target
`CE_ALPHA=0.05`:

| Result | Command |
|---|---|
| DECOMP | `python run_ccg.py <14/39/57/118> --time-limit <s>` |
| Pure Branch-and-Sandwich | `python run_bs.py <grid> --fresh --time-limit <s>` |
| Single-level Gurobi baseline | `python run_lp_single_level.py <grid> --time-limit <s>` |
| Weight sensitivity | add `CE_WEIGHTS=uniform`, `no_react`, `no_cap` or `no_util` |

**Query III (decarbonization planning).** `notebooks/wcep_leftraru/run_i<grid>_<A|b>_dual*.py`
with the CSV data in the same folder. These scripts produced Table 3 and the rho sensitivity. The folder `security_constrained_decarbonization_planning/` holds the same case study as one notebook. The mutable range is `WCEP_RHO` (default 0.15).
Family A lowers synchronous capacity from (1-rho) to 100 % of its value. Family b moves the
inertia requirements and IBR bounds within +/-rho.

All reported runs used the NLHPC Leftraru cluster, 8 cores per job, Gurobi 12.0.2.

## Dependencies

Install the required packages using:

```bash
pip install -r requirements.txt
```

### Gurobi License

This project uses the [Gurobi](https://www.gurobi.com/) optimizer, which requires a
valid license. Set the `GRB_LICENSE_FILE` environment variable to point to your
license file, e.g.:

```bash
export GRB_LICENSE_FILE=/path/to/gurobi.lic     # Linux / macOS
$env:GRB_LICENSE_FILE = "C:\path\to\gurobi.lic" # Windows PowerShell
```

## Usage

The notebooks under `notebooks/` are self-contained; open them from their own
directory so that relative data paths resolve.

The unit-commitment experiments run from `uc_experiments/` — the modules import one
another by name, so run scripts and notebooks from inside that directory:

```bash
cd uc_experiments
python run_pipeline.py            # local run
sbatch run_pipeline.slurm         # on the Leftraru (NLHPC) cluster
```

Data paths are resolved relative to each script/notebook, so no absolute paths need
editing after cloning.

## Contributing

This is a research repository accompanying a paper in preparation. Please open an
issue before submitting substantial changes.
