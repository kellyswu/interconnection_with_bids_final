# interconnection_with_bids_final
Reliability-study-based interconnection process with Willingness-to-Pay (WTP) for transmission bids from projects

README updated 20261205

This github contains a PJM Phase-I style reliability study (N-1 contingencies) with the inclusion of WTP information to create a one-stage terminating queue process. It is a proof-of-concept of how including WTP bids can result in a cluster study process that is guaranteed to terminate within one iteration, compared to the current status quo of dropouts and restudies that prolongs interconnection time.

The MicrosoftSFM grid is used; data from the grid is in the folder synthetic_PJM_grid. The synthetic_PJM_grid folder also contains data on TC 1 cluster study projects that applied for interconnection in PJM, mapped to buses on the synthetic SFM grid.

Additional data like EEFORd factors and transmission costs (lines/transformers) are in the folder addl_data.

All code is run in final_model.py. There is no optimization in the reliability study.

Results are in the folder run_results, indicating which projects were accepted to connect (subset of projects such that their WTP < assigned transmission upgrade costs).

The accompanying writeup will be loaded in once finished - as the final report for the class 15.s09 at MIT taken Fall 2026.

If questions, reach out to Kelly Wu kswu@mit.edu and Rohan Datta r_datta@mit.edu.