# Security-Constrained Decarbonization Planning

This folder contains the implementation and data used for the
security-constrained decarbonization planning case study (Query III).

The model considers multi-year generation dispatch, investment in
inverter-based resources (IBRs), and frequency-security requirements.

## Main file

- `WCEP_Descarbonizacion_Unificado.ipynb`  
  Main notebook containing the forward planning model and the
  counterfactual explanation formulations.

## Test systems

The experiments are performed on the IEEE 14-, 39-, 57-, and 118-bus systems.
The IEEE 118-bus data are built by `build_ieee118_data.py` from the PGLib case
(the fleet is scaled by 3.39 to the PGLib load, with PGLib line ratings).

The folder includes the processed generation, demand, renewable-profile,
and network data required to reproduce the experiments.

## Run scripts

The reported runs use the standalone scripts `run_i<system>_<family>_<method>.py`
(family `A` or `b`, method `dual` for Bilinear or `padm` for PADM-W + Bilinear).
Each CE problem is solved to a relative MIP gap of 0 with a 120-minute limit for
the whole script. The mutable range is read from the environment variable `RHO`
(default 0.15), and for IEEE 118 the emissions limit from `EPS_CO2`.

## Input data in JSON

`uc_experiments/Data/ieee<system>_planning.json` (systems 14, 39, 57, 118) holds the Query III
inputs exactly as the model uses them: nodal demand per bus, period and year (after growth and
any rescaling), generator and IBR data, solar availability, lines, inertia and FFR requirements,
the period weights, the factual emissions, and the emission limit and mutable ranges of the
reported CEs. The files are written by `ieee_planning_json.py <system>`, which runs the forward
script `run_i<system>_fw.py` in this folder. IEEE 14 weights the operating cost and the
emissions of each period by 365 days. The other systems use weight 1, as in their CE scripts. The IEEE 39 forward script weights by 365, but its factual solution is the same with weight 1.

## Counterfactual parameters

Two families of mutable parameters are considered:

- Maximum capacities of synchronous generators (`Pmax`)
- Inertia requirements and IBR investment bounds

The desired set imposes a reduction in emissions relative to the
forward solution.

## Solution methods

The counterfactual problem is reformulated using primal feasibility,
dual feasibility, and strong duality.

Two solution strategies are included:

1. Direct solution of the resulting nonconvex bilinear formulation
   using Gurobi.
2. PADM-W used as a warm start, followed by the same bilinear
   strong-duality formulation.

## Requirements

A valid Gurobi license is required.

The main Python dependencies are listed in the repository-level
`requirements.txt`.
