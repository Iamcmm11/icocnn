# Vivado batch: vivado -mode batch -source build_integrated.tcl -tclargs PART OUT CONV_IP TEMP_IP MABA_IP ?bram? ?testbench.sv?
if {$argc ni {5 6 7}} {error "expected PART OUT CONV_IP TEMP_IP MABA_IP ?bram? ?testbench.sv?"}
lassign $argv part out conv_ip temp_ip maba_ip feature_mode testbench
if {$feature_mode ni {{} bram}} {error "unknown feature mode: $feature_mode"}
file mkdir $out
create_project -force ifan_integrated $out -part $part
set_property ip_repo_paths [list $conv_ip $temp_ip $maba_ip] [current_project]
update_ip_catalog
add_files [file join [file dirname [file normalize [info script]]] ifan_axi_sequencer.v]
create_bd_design ifan_pl
set clk [create_bd_port -dir I -type clk -freq_hz 200000000 aclk]
set rst [create_bd_port -dir I -type rst aresetn]
set_property CONFIG.POLARITY ACTIVE_LOW $rst
set conv [create_bd_cell -type ip -vlnv ifan.org:hls:ifan_r1_convico_top:1.0 conv]
set temp [create_bd_cell -type ip -vlnv ifan.org:hls:ifan_r1_temporal_norm_top:1.0 temporal]
set maba [create_bd_cell -type ip -vlnv ifan.org:hls:maba_ps_pl_top:1.0 maba]
set seq [create_bd_cell -type module -reference ifan_axi_sequencer sequencer]
set fifo [create_bd_cell -type ip -vlnv xilinx.com:ip:axis_data_fifo:2.0 commands]
set_property -dict [list CONFIG.TDATA_NUM_BYTES 16 CONFIG.FIFO_DEPTH 512 CONFIG.HAS_TLAST 0] $fifo
make_bd_intf_pins_external [get_bd_intf_pins commands/S_AXIS]
connect_bd_intf_net [get_bd_intf_pins commands/M_AXIS] [get_bd_intf_pins sequencer/S_AXIS_CMD]
foreach name {window_done error} {
    set port [create_bd_port -dir O $name]
    connect_bd_net $port [get_bd_pins sequencer/$name]
}
set ctrl [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 control]
set_property -dict [list CONFIG.NUM_SI 1 CONFIG.NUM_MI 3] $ctrl
connect_bd_intf_net [get_bd_intf_pins sequencer/M_AXI] [get_bd_intf_pins control/S00_AXI]
set i 0
foreach core {conv temporal maba} {
    connect_bd_intf_net [get_bd_intf_pins control/M0${i}_AXI] [get_bd_intf_pins $core/s_axi_control]
    incr i
}
# Feature and parameter traffic from HLS IPs is arbitrated onto one exported
# DDR-facing AXI master. The PS/DDR shell and cache fences are added by the
# board platform; this block design does not contain them.
set masters {}
set feature_masters {}
set feature_ports {conv/m_axi_gmem0 conv/m_axi_gmem2 temporal/m_axi_gmem0 temporal/m_axi_gmem2 maba/m_axi_gmem0}
foreach core {conv temporal maba} {
    foreach pin [get_bd_intf_pins -of_objects [get_bd_cells $core] -filter {MODE == Master}] {
        if {$feature_mode eq "bram" && [string trimleft $pin "/"] in $feature_ports} {
            lappend feature_masters $pin
        } else {
            lappend masters $pin
        }
    }
}
set count [llength $masters]
set fabric [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 memory]
if {$count <= 16} {
    set_property -dict [list CONFIG.NUM_SI $count CONFIG.NUM_MI 1] $fabric
    set i 0
    foreach master $masters {
        connect_bd_intf_net $master [get_bd_intf_pins [format "memory/S%02d_AXI" $i]]
        incr i
    }
} else {
    # Parameter partitioning may expose more than sixteen HLS AXI masters.
    # Fan them into 16-input banks, then converge the banks at the DDR port.
    set bank_count [expr {($count + 15) / 16}]
    set_property -dict [list CONFIG.NUM_SI $bank_count CONFIG.NUM_MI 1] $fabric
    set bank 0
    set port 0
    while {$port < $count} {
        set bank_name [format "ddr_bank_%02d" $bank]
        set remaining [expr {$count - $port}]
        set bank_inputs [expr {$remaining > 16 ? 16 : $remaining}]
        set bank_cell [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 $bank_name]
        set_property -dict [list CONFIG.NUM_SI $bank_inputs CONFIG.NUM_MI 1] $bank_cell
        for {set i 0} {$i < $bank_inputs} {incr i} {
            set master [lindex $masters [expr {$port + $i}]]
            connect_bd_intf_net $master [get_bd_intf_pins [format "%s/S%02d_AXI" $bank_name $i]]
        }
        connect_bd_intf_net [get_bd_intf_pins [format "%s/M00_AXI" $bank_name]] [get_bd_intf_pins [format "memory/S%02d_AXI" $bank]]
        incr port $bank_inputs
        incr bank
    }
}
# Window features and parameter images live in PS DDR. Export the shared
# compute AXI path for the board platform to connect to its PS/DDR interconnect.
make_bd_intf_pins_external [get_bd_intf_pins memory/M00_AXI]
set_property name M_AXI_DDR [get_bd_intf_ports M00_AXI_0]
if {$feature_mode eq "bram"} {
    # Model the PS DDR aperture for this standalone build. The parent
    # platform must allocate parameter and output buffers within it.
    set ddr_segment [get_bd_addr_segs M_AXI_DDR/Reg]
    foreach master $masters {
        assign_bd_address -offset 0 -range 2G -target_address_space [get_bd_addr_spaces -of_objects $master] $ddr_segment
    }
    if {[llength $feature_masters] != [llength $feature_ports]} {
        error "expected dedicated feature-only AXI ports on all three HLS IPs"
    }
    # One 256 KiB aperture, with feature slots at 0/64/128 KiB. Each slot
    # holds 46,080 bytes. S_AXI_FEATURE loads a slot before the command sequence.
    # No feature port in this list can access the DDR-facing interconnect.
    set feature [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 feature]
    set_property -dict [list CONFIG.NUM_SI 6 CONFIG.NUM_MI 1] $feature
    set i 0
    foreach master $feature_masters {
        connect_bd_intf_net $master [get_bd_intf_pins [format "feature/S%02d_AXI" $i]]
        incr i
    }
    make_bd_intf_pins_external [get_bd_intf_pins feature/S05_AXI]
    set_property name S_AXI_FEATURE [get_bd_intf_ports S05_AXI_0]
    set controller [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_bram_ctrl:4.1 scratch_ctrl]
    set_property -dict [list CONFIG.DATA_WIDTH 32 CONFIG.SINGLE_PORT_BRAM 1 CONFIG.ECC_TYPE 0] $controller
    connect_bd_intf_net [get_bd_intf_pins feature/M00_AXI] [get_bd_intf_pins scratch_ctrl/S_AXI]
    apply_bd_automation -rule xilinx.com:bd_rule:bram_cntlr -config {BRAM "Auto"} [get_bd_intf_pins scratch_ctrl/BRAM_PORTA]
    set feature_segment [get_bd_addr_segs scratch_ctrl/S_AXI/Mem0]
    foreach master [concat $feature_masters [get_bd_intf_ports S_AXI_FEATURE]] {
        set space [get_bd_addr_spaces -of_objects $master]
        if {[llength $space] != 1} {error "expected one AXI address space for $master"}
        assign_bd_address -offset 0x40000000 -range 256K -target_address_space $space $feature_segment
    }
}
foreach pin [get_bd_pins -hier -filter {TYPE == clk && DIR == I}] {
    if {[llength [get_bd_nets -quiet -of_objects $pin]] == 0} {connect_bd_net $clk $pin}
}
foreach pin [get_bd_pins -hier -filter {TYPE == rst && DIR == I}] {
    if {[llength [get_bd_nets -quiet -of_objects $pin]] == 0} {connect_bd_net $rst $pin}
}
set seq_space [get_bd_addr_spaces -of_objects [get_bd_cells sequencer]]
foreach {core base} {conv 0x00010000 temporal 0x00020000 maba 0x00030000} {
    assign_bd_address -offset $base -range 64K -target_address_space $seq_space [get_bd_addr_segs $core/s_axi_control/Reg]
}
validate_bd_design
save_bd_design
generate_target all [get_files ifan_pl.bd]
make_wrapper -files [get_files ifan_pl.bd] -top -import
set_property top ifan_pl_wrapper [current_fileset]
if {$testbench ne {}} {
    add_files -fileset sim_1 -norecurse $testbench
    set_property top tb_v19_integrated [get_filesets sim_1]
    set_property xsim.simulate.runtime 0ns [get_filesets sim_1]
    launch_simulation
    run all
    close_sim
    exit
}
set_property STEPS.SYNTH_DESIGN.ARGS.FLATTEN_HIERARCHY rebuilt [get_runs synth_1]
set xdc [open [file join $out clock.xdc] w]
puts $xdc {create_clock -name ap_clk -period 5.000 [get_ports aclk]}
close $xdc
add_files -fileset constrs_1 [file join $out clock.xdc]
launch_runs synth_1 -jobs 4
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] ne "100%"} {error "integrated synthesis failed"}
open_run synth_1
report_utilization -hierarchical -file [file join $out utilization_hier.rpt]
report_utilization -file [file join $out utilization.rpt]
report_timing_summary -file [file join $out timing_synth.rpt]
write_checkpoint -force [file join $out integrated_synth.dcp]
exit
