# Historical, source-mismatched power assessment

This folder is retained for provenance. Its Vivado power log opens the archived DCP
`/mnt/disk2/cmm/IFAN_Edge_outputs/pl_accel_tG5DnS/bram_p2/integrated_synth.dcp`
(SHA-256 `9aa67f9ca375bb239d60a227c35e45763a0f5fdf6a4a3e51509eeff5dc6fe6d1`),
which is not the corrected O1 hierarchy DCP (SHA-256
`bae2782174f5f386e569d65b7535dd9f21db08e6941a989d123d51075dfd4f66`). The
previous generated summary combined those old power reports with corrected O1
standalone cycles, so it is not a valid same-snapshot assessment.

Do not cite the old `RESULTS.md`, `summary.json`, or power values as corrected O1
results. The matching scan is stored beside the current hierarchy reports in
`../integrated_zu7ev_p2_temporal_o1_synth_20261120/reports/` and is summarized in
the new `../pl_energy_assessment_20261120/` output.
