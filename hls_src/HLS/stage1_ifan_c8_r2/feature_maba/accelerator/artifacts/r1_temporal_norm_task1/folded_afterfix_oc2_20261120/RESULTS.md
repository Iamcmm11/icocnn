# Corrected Folded Temporal/LN O2 Candidate — ZU7EV

- Source correction: reset the folded MAC accumulation for each valid frame.
- Configuration: xczu7ev-ffvc1156-2-e, 5 ns; 18/4 input, 20/4 weight, 24/8 activation, 40/18 accumulator; folded temporal MAC, output-channel parallel factor 2.
- Full-window functional regression: five blocks × four T=6 windows passed HLS CSim; max output error 2.23875e-4; invalid tail outputs zero.
- CSynth: 592,669 worst cycles/window; estimated period 3.650 ns; 28,667 LUT / 12,010 FF / 37 DSP / 134 BRAM18K.
- No RTL co-simulation; not packaged into an integrated hierarchy.
