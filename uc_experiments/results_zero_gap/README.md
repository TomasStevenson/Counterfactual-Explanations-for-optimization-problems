# Zero-gap results (revision 1)

Raw outputs of the runs reported in Tables 1 and 2 of the revised manuscript.
Every run has a time limit of 120 minutes and solves its MIP problems to a
relative gap of 0 (`MIPGap 0` in `../gurobi.env`).

- `query1/ncx_<system>.json`, `ncx_timing_<system>.csv`: NCXplain (Table 1).
- `query2/bs_result_<system>.json`: pure Branch-and-Sandwich (Table 2).
- `query2/ccg_<system>.json`: DECOMP, B&S warm start plus CCG (Table 2).
