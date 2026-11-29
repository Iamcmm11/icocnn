# R1 causal Temporal + LayerNorm standalone CSim

- Target context: ZU7EV `xczu7ev-ffvc1156-2-e`, 5 ns; this is CSim, not synthesis.
- Top performs ConvIco-output ReLU/masking, stateful causal temporal convolution, LayerNorm and optional post-LayerNorm ReLU. Five block indices retain five independent histories.
- Task 1: five block history banks × four contiguous windows = 20 calls.
- Result: all 20 outputs finite and pass; max node error `2.23875e-4`; invalid 4-frame tail output exactly zero. Reset is asserted on first window per block and history retained across the next three.
