proc option {name fallback} {
    if {[info exists ::env($name)] && $::env($name) ne ""} {
        return $::env($name)
    }
    return $fallback
}

set src [file dirname [file normalize [info script]]]
set lanes [option MABA_LANES 4]
set fixed [option MABA_FIXED_STATE 0]
set diff [option MABA_DIFF_UPDATE 1]
set gate [option MABA_GATE_LUT 0]
set full [option MABA_FULL_FIXED 0]
if {$full eq "1"} {set fixed 1; set gate 1}
set act_width [option MABA_ACT_WIDTH 24]
set act_integer [option MABA_ACT_INTEGER 8]
set weight_width [option MABA_WEIGHT_WIDTH 18]
set acc_width [option MABA_ACC_WIDTH 48]
set acc_integer [option MABA_ACC_INTEGER 16]
set var_width [option MABA_VAR_WIDTH 32]
set var_integer [option MABA_VAR_INTEGER 12]
set var_acc_width_extra [option MABA_VAR_ACC_WIDTH_EXTRA 2]
set var_acc_integer_extra [option MABA_VAR_ACC_INTEGER_EXTRA 2]
set var_work_width_extra [option MABA_VAR_WORK_WIDTH_EXTRA 12]
set var_work_integer_extra [option MABA_VAR_WORK_INTEGER_EXTRA 2]
set linear_unroll [option MABA_LINEAR_UNROLL 1]
set mode [option MABA_WIN_MODE synth]
set pspl [option MABA_PS_PL 0]
set fp32_resident [option MABA_FP32_RESIDENT 0]
if {$fp32_resident eq "1" && ($pspl ne "1" || $full ne "1")} {
    error "MABA_FP32_RESIDENT requires MABA_PS_PL=1 and MABA_FULL_FIXED=1"
}
set frame_stream [option MABA_FRAME_STREAM_TEST 0]
set maba_t [option MABA_T 6]
set part [option MABA_PART xc7vx485tffg1761-2]
set clock [option MABA_CLOCK_NS 5.0]
set csim_windows [option MABA_WIN_CSIM_WINDOWS 2]
set csim_scenes [option MABA_WIN_CSIM_SCENES 1]
set csim_output [option MABA_WIN_OUTPUT ""]
set data [file normalize [option MABA_DATA [file join $src artifacts data_b0_window]]]
set root [file normalize [option MABA_WIN_ROOT [file join $src _work]]]
set width_tag "a${act_width}i${act_integer}_w${weight_width}_acc${acc_width}i${acc_integer}_v${var_width}i${var_integer}_vacc${var_acc_width_extra}i${var_acc_integer_extra}_vwork${var_work_width_extra}i${var_work_integer_extra}_u${linear_unroll}"
if {$fp32_resident eq "1"} {append width_tag "_residentfp32"}
set project [file join $root window_pspl${pspl}_l${lanes}_q${fixed}_d${diff}_g${gate}_f${full}_s${frame_stream}_t${maba_t}_${width_tag}]
set staged [file join $root sources_window_pspl${pspl}_l${lanes}_q${fixed}_d${diff}_g${gate}_f${full}_${width_tag}]
set flags "-std=c++14 -DMABA_T=$maba_t -DMABA_LANES=$lanes -DMABA_FIXED_STATE=$fixed -DMABA_DIFF_UPDATE=$diff -DMABA_GATE_LUT=$gate -DMABA_FULL_FIXED=$full -DMABA_PS_PL=$pspl -DMABA_FRAME_STREAM_TEST=$frame_stream -DMABA_ACT_WIDTH=$act_width -DMABA_ACT_INTEGER=$act_integer -DMABA_WEIGHT_WIDTH=$weight_width -DMABA_ACC_WIDTH=$acc_width -DMABA_ACC_INTEGER=$acc_integer -DMABA_VAR_WIDTH=$var_width -DMABA_VAR_INTEGER=$var_integer -DMABA_VAR_ACC_WIDTH_EXTRA=$var_acc_width_extra -DMABA_VAR_ACC_INTEGER_EXTRA=$var_acc_integer_extra -DMABA_VAR_WORK_WIDTH_EXTRA=$var_work_width_extra -DMABA_VAR_WORK_INTEGER_EXTRA=$var_work_integer_extra -DMABA_LINEAR_UNROLL=$linear_unroll"
append flags " -DMABA_FP32_RESIDENT=$fp32_resident"

file mkdir $staged
foreach name {maba_window.hpp maba_fixed_types.hpp maba_window.cpp maba_fixed_window.cpp maba_ps_pl_top.cpp maba_top.hpp test_window.cpp} {
    file copy -force [file join $src $name] [file join $staged $name]
}
set design_file maba_window.cpp
if {$full eq "1"} {set design_file maba_fixed_window.cpp}
set top_name maba_window_top
if {$pspl eq "1"} {set top_name maba_ps_pl_top}
cd $root
open_project -reset $project
set_top $top_name
add_files [file join $staged $design_file] -cflags $flags
if {$pspl eq "1"} {
    add_files [file join $staged maba_ps_pl_top.cpp] -cflags $flags
}
add_files -tb [file join $staged test_window.cpp] -cflags $flags
open_solution -reset sol1
set_part $part
create_clock -period $clock -name default
set csim_args [list $data $csim_windows $csim_scenes]
if {$csim_output ne ""} {
    set csim_output [file normalize $csim_output]
    file mkdir $csim_output
    lappend csim_args $csim_output
}
csim_design -O -argv $csim_args
if {$mode ne "csim"} {
    csynth_design
}
if {$mode eq "cosim"} {
    cosim_design -rtl verilog -trace_level none -argv "$data 2 1"
}
exit
