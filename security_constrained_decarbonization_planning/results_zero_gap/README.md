# Zero-gap results (revision 1)

Logs of the runs reported in Tables 3 to 5 of the revised manuscript.
File names are `q3z_<system>_<family>_<method>_p<rho>_<job>.out`, with rho in percent.
Each CE problem is solved to a relative MIP gap of 0 with a 120-minute limit.

`ieee118/` holds the IEEE 118-bus runs reported in the paper, built with the
inertia constants of the synchronous units scaled by the fleet factor 3.39
(`build_ieee118_data.py`). File names are `h118_<family>_<method>_c<cut>[_p<rho>]_<job>.out`,
with the emissions cut of year 3 in percent (reported: 3.5 %). The run of
`A_padm` at 3.5 % was cancelled after it passed the 120-minute limit inside PADM-W.

`ieee118/unscaled_inertia/` holds the earlier runs without that scaling. There the
FFR requirement alone covers the inertia requirement, the inertia constraint never
binds, and no CE exists for any cut of 0.1 % or more.
