# Corrected Folded Temporal/LN O1 — ZU7EV

- Source correction: reset the folded MAC accumulation for each valid frame; this preserves the causal per-frame convolution instead of accumulating across frames.
- Configuration: xczu7ev-ffvc1156-2-e, 5 ns; FP32 `data_t` feature/weight ports; folded temporal MAC casts samples into 40/18 `acc_t`, uses 20/4 weights and 24/8 `act_t` history. Build flags also define 18/4 `input_t`, which the folded Temporal loop does not use for its sample cast; output-channel parallel factor 1.
- Full-window functional regression: five blocks × four T=6 windows passed HLS CSim; max output error 2.23875e-4; invalid tail outputs zero.
- Standalone RTL co-sim: fusion0, two consecutive T=6 windows; Verilog Pass; latency min/avg/max 863,902 / 867,785 / 871,668 cycles; max C/RTL error 1.00136e-4. This does not validate the five-block integrated scheduler.
- CSynth: 859,549 worst cycles/window; estimated period 3.650 ns; 25,496 LUT / 11,209 FF / 34 DSP / 133 BRAM18K.
- Not in the archived 11/19 integrated hierarchy; no post-fix multi-IP RTL or board implementation.
