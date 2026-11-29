# R1 geometry ConvIco standalone CSim

- Target context: ZU7EV `xczu7ev-ffvc1156-2-e`, 5 ns; this is CSim, not synthesis.
- Top performs only direct-geometry R1 ConvIco. It is separated from activation, temporal convolution and LayerNorm.
- Task 1: five block weight sets × four windows = 20 calls.
- Result: all 20 valid-frame comparisons pass; max error `2.74226e-4` against FP32 ConvIco golden. Invalid tail frame Conv values are allowed to contain bias; the next stage masks invalid frames before temporal state update and output.
