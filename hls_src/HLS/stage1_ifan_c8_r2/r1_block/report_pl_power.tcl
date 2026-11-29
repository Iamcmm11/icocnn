# Synthesis-stage sensitivity only; not board power or workload energy.
# vivado -mode batch -source report_pl_power.tcl -tclargs DCP OUTPUT_DIR
if {$argc != 2} {error "expected synthesized DCP and output directory"}
lassign $argv checkpoint output_dir
file mkdir $output_dir
open_checkpoint $checkpoint
set metadata [open [file join $output_dir assumptions.txt] w]
puts $metadata "tool=[version -short]"
puts $metadata "checkpoint=[file normalize $checkpoint]"
puts $metadata "part=[get_property PART [current_design]]"
puts $metadata "stage=synthesis; placement/routing and timing closure absent"
puts $metadata "boundary=standalone PL wrapper including exported IO; excludes PS, DDR and board regulators"
puts $metadata "activity=vectorless propagation; NOT a workload SAIF trace"
puts $metadata "input_static_probability=0.5; reset held inactive; tool default thermal/voltage assumptions"
puts $metadata "clock_period_ns=[get_property PERIOD [get_clocks]]"
close $metadata
set data_ports [get_ports -filter {DIRECTION == IN}]
set data_ports [filter $data_ports {NAME != aclk && NAME != aresetn}]
foreach toggle {6.25 12.5 25.0} {
    set_switching_activity -static_probability 0.5 -toggle_rate $toggle $data_ports
    set_switching_activity -static_probability 1.0 -toggle_rate 0 [get_ports aresetn]
    set tag [string map {. p} $toggle]
    report_power -file [file join $output_dir power_toggle_${tag}.rpt]
}
report_utilization -file [file join $output_dir utilization.rpt]
report_timing_summary -file [file join $output_dir timing_synth.rpt]
exit
