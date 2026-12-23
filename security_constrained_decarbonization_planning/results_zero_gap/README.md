# Zero-gap results (revision 1)

Logs of the runs reported in Tables 3 to 5 of the revised manuscript.
File names are `q3z_<system>_<family>_<method>_p<rho>_<job>.out`, with rho in percent.
Each CE problem is solved to a relative MIP gap of 0 with a 120-minute limit.

`ieee118/` holds the IEEE 118-bus runs: `q3z_*` are the reported runs,
`q3_118_fw_*` is the factual planning run, `q3_118_*_r<cut>_*` are the probes
with emissions cuts of 0 to 8 % (no CE for any cut of 0.1 % or more), and
`q3_118_dbx_*` repeat the 1 % cut with dual bounds 100 times larger.
