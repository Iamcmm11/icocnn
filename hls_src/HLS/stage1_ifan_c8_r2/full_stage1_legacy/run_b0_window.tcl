proc option {name fallback} {
    if {[info exists ::env($name)] && $::env($name) ne ""} {return $::env($name)}
    return $fallback
}

set repo [file normalize [file join [file dirname [info script]] ../../../..]]
set legacy [file normalize [file dirname [info script]]]
set stage [file normalize [file join $legacy ..]]
set maba [file normalize [file join $stage feature_maba]]
set accelerator [file normalize [file join $maba accelerator]]
set post [file normalize [file join $stage post_maba]]
set project_root [file normalize [file join $accelerator _work]]
set project [file join $project_root ifan_b0_window_l4_q1_u1]
set data [file normalize [option B0_CHAIN_DATA [file join $accelerator artifacts data_b0_full_chain integrated12]]]
set mode [option B0_CHAIN_MODE csim]
set flags "-std=c++14 -DIFAN_FORCE_FP32 -DMABA_FULL_FIXED=1 -DMABA_LANES=4 -DMABA_LINEAR_UNROLL=1 -DMABA_ACT_WIDTH=20 -DMABA_ACT_INTEGER=7 -DMABA_WEIGHT_WIDTH=16 -DMABA_ACC_WIDTH=40 -DMABA_ACC_INTEGER=14 -DMABA_VAR_WIDTH=24 -DMABA_VAR_INTEGER=10 -I$legacy -I[file join $stage feature_maba] -I[file join $maba accelerator] -I$post"

file mkdir $project_root
open_project -reset $project
set_top ifan_b0_window_top
add_files [file join $legacy ifan_b0_window.cpp] -cflags $flags
add_files [file join $legacy ifan_stage1.cpp] -cflags $flags
add_files [file join $legacy ifan_stage1_engines.cpp] -cflags $flags
add_files [file join $post ifan_stage1_post.cpp] -cflags $flags
add_files -tb [file join $legacy test_ifan_b0_window.cpp] -cflags $flags
open_solution -reset sol1
set_part xc7vx485tffg1761-2
create_clock -period 5.0 -name default
csim_design -O -argv $data
if {$mode eq "synth" || $mode eq "cosim"} {csynth_design}
if {$mode eq "cosim"} {cosim_design -rtl verilog -trace_level none -argv $data}
exit
