# B0 pre-MABA operator mapping

> 本文保存 MABA 的早期数学推导和算子记录。最新 R1 + MABA 配置、corrected O1 hierarchy
> 资源/功耗身份、整链边界以及芯片风格图，以 [PL 硬件链路与方法论](../../PL_HARDWARE_METHOD_AND_RESULTS.md)
> 为准。下方旧的独立 IP 数字属于历史版本，不能与当前层次结果混用。

The subject is the frozen PHAT-only B0 `FeatureMABATemporalRefiner`, with
8 input/output channels, 16 normalized latent channels, 8 recurrent channels,
240 independent positions, and causal kernel length 3. The checkpoint SHA-256
is `00dfc38d64feb4c4a425da74978a58659905de7dd129b592edfdcede14a38c13`.
No claim in this note applies automatically to another checkpoint.

## Recurrence and error propagation

For each position and state channel, let `beta_t = sigmoid(-g_t)`. The trained
recurrence is exactly `h_t = (1-beta_t) h_(t-1) + beta_t q_t` over real numbers.
The hardware form `h_t = h_(t-1) + beta_t (q_t-h_(t-1))` removes one explicit
state multiply. Because `0 <= beta_t <= 1`, each exact state is in the convex
hull of the initial state and the candidates seen so far.

Let `qhat`, `betahat`, and `hhat` denote quantized values and let `eta_t` bound
the rounding of the final update. Subtracting the exact and approximate
recurrences gives the componentwise bound

```text
E_t <= (1-beta_t) E_(t-1)
     + beta_t |q_t-qhat_t|
     + |beta_t-betahat_t| |qhat_t-hhat_(t-1)| + eta_t.
```

This is a finite-window bound even when the gate approaches zero. A geometric
bound requires the additional, verified condition `1-beta_t <= rho < 1` on
every step being claimed. `audit_state_bound.py` checks the recurrence bound
on full B0 sequences with 18-bit state, 16-bit gate and no saturation. It is
an isolated scan bound: it does not cover upstream fixed-point projection or
the final readout, which are checked separately against the model output.

The sigmoid derivative is bounded by 1/4, so a gate-logit perturbation of
`epsilon_g` contributes at most `epsilon_g/4` before gate quantization. Linear
interpolation on a uniform sigmoid table has error at most `h^2 M_2/8`, where
`M_2 = max |sigmoid''| = sqrt(3)/18`. For `h=1/16`, this is below `4.70e-5`
inside `[-8,8]`. Saturating outside that range adds at most `3.36e-4` relative
to the exact sigmoid. The frozen four-scene B0 export has gate logits within
`[-2.314,2.308]`, so its measured samples do not use the saturation branches.

For the 16-channel LayerNorm with epsilon `1e-5`, write `u=P x`, where `P`
subtracts the channel mean, and `s^2=||u||_2^2/16+epsilon`. The Jacobian of
`u/s` has spectral norm at most `1/s`; therefore the learned affine LayerNorm
has an L2 Lipschitz bound `||gamma||_infinity/sqrt(epsilon)`. This is valid for
all finite inputs, though deliberately conservative near zero variance. Weight
quantization, accumulation rounding and the reciprocal-square-root error must
be added before propagating the bound through the state projection.

## Fixed-point contract

`maba_fixed_window.cpp` supports a default signed 24/8 activation, signed
18/3 weight, signed 48/16 accumulation and unsigned 32/12 variance format.
The selected B0 candidate uses signed 20/7 activations, signed 16-bit weights,
signed 40/14 MAC accumulation and unsigned 24/10 reciprocal-standard-deviation
storage; state remains signed 18/6 and gate unsigned 18/1. The LayerNorm variance
reduction uses a widened signed 42/16 accumulator, then a 36/12 unsigned working
format for division by 16, adding epsilon `1e-5`, and the reciprocal-square-root
input. This keeps epsilon representable and covers the declared variance range
under `|mixed| <= 43.84`; the reciprocal standard deviation is rounded back to
24/10. The 257-entry sigmoid table replaces `exp` and division.

For the explicit input contract `|x| <= 8`, row-sum bounds from the B0 weights
give `|in_proj| <= 17.19`, `|in_proj+DWConv| <= 43.84`, and `|q|,|g| <= 12.13`
before quantization. LayerNorm's normalized vector has absolute components at
most `sqrt(16)`, giving an affine output bound below 4.72. A vector confined
to `[-43.84,43.84]` has population variance at most `43.84^2 < 4096`, so the
selected variance representation has headroom. Convex state updates keep the
state below the candidate bound, within the signed 18/6 range. These are
checkpoint- and input-contract-specific range arguments, not an unlimited
input guarantee. Fixed-point rounding can enlarge each bound slightly; the
implementation must reject or separately report any saturation observed on
the evaluation corpus.

## Evidence and claims

The existing v2 FP32 IP has a Verilog Pass report for three independent
six-frame transactions. The epsilon-preserving MABA wrapper has four-scene
HLS C simulation including constant, near-constant and high-variance LayerNorm
tests. Its 1/2/4-lane resource sweep was run before widening the variance work
format; only the 4-lane candidate was resynthesized with the full range guard.
The final shared R1 + MABA candidate has a three-recording, 227-frame/39-window
HLS C simulation. Both the original combined C++ top and the split operator
harness produce frozen-readout coordinate error at most `1.0243e-4`, below the
`5e-4` acceptance limit; maximum intermediate MABA feature error is
`2.6321e-3`. Invalid 4-frame and 1-frame tail padding is exactly zero, and
valid=0 probes leave state unchanged. Reset replay is bit-exact. The split
harness serially calls ConvIco and folded Temporal+LayerNorm for each of the
five block parameter/history banks, then runs MABA. The explicit probe and
reset-replay CSim confirmation is archived at
`artifacts/shared_split_csim_227_o1_afterfix_20261120/RESULTS.md`. This corrected O1 run used OC=2 ConvIco without `IFAN_R1_CACHE_CONV_WEIGHT`, so it validates the uncached numerical path rather than the exact cached-P2 hierarchy configuration.

Whole-top and monolithic R1 CSynth attempts did not produce HLS resource
reports. Historical standalone ConvIco and Temporal+LayerNorm reports belong to
their own IP versions; the folded v1 result was 25,439 LUT / 11,243 FF / 34
DSP / 133 BRAM18K at 823,069 cycles. Corrected O1 is 25,496 LUT / 11,209 FF /
34 DSP / 133 BRAM18K at 859,549 cycles. Do not add independent HLS reports and
call the sum an integrated top. The current ZU7EV P2 + corrected O1 + MABA4
feature-BRAM hierarchy completed Vivado synthesis at 133,521 LUT / 111,284 FF /
366 DSP / 175 BRAM tiles. Setup WNS is `+1.309 ns`, but hold WHS is `-0.269 ns`
across 14,713 endpoints, so timing is not closed. It includes the 256 KiB
feature scratch, but PS/DDR shell, descriptor runtime, multi-IP BRAM transactions,
and integrated RTL co-simulation are still pending. The matching vectorless
power scan is 3.675/3.688/3.712 W from the same DCP; it is not board power or
measured inference energy. See the [hierarchy report](artifacts/integrated_zu7ev_p2_temporal_o1_synth_20261120/RESULTS.md).
The ZU9EG synthesis remains blocked by the missing device Synthesis license.
The HLS estimates are not placed-and-routed throughput. The RTX 6000 software
baseline is `52.423 ms` over the same recordings, including H2D, frozen B0
forward and synchronized D2H under `torch.inference_mode()`; it is not a
measured FPGA speedup.
