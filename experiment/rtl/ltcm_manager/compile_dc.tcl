# Run from any directory with DC_TARGET_LIBRARY pointing to a target .db.
set source_dir [file dirname [file normalize [info script]]]
set target_library [list [file normalize $::env(DC_TARGET_LIBRARY)]]
set link_library [concat [list *] $target_library]
set period $::env(DC_CLOCK_PERIOD)
foreach segments {4 8} {
    set out [file join [file normalize $::env(DC_OUTPUT)] seg$segments]
    file mkdir $out
    remove_design -all
    analyze -format sverilog [file join $source_dir ltcm_manager.sv]
    elaborate ltcm_manager -parameters "SEGMENTS=$segments"
    link
    create_clock -name core_clk -period $period [get_ports clk]
    set_clock_uncertainty [expr {$period * 0.05}] [get_clocks core_clk]
    set_input_delay [expr {$period * 0.10}] -clock core_clk [remove_from_collection [all_inputs] [get_ports {clk rst_n}]]
    set_output_delay [expr {$period * 0.10}] -clock core_clk [all_outputs]
    set_false_path -from [get_ports rst_n]
    check_design > [file join $out check_design.rpt]
    compile_ultra -no_autoungroup
    report_timing -max_paths 20 > [file join $out timing.rpt]
    report_area -hierarchy > [file join $out area_hier.rpt]
    report_power -hierarchy > [file join $out leakage_power_hier.rpt]
    write -format verilog -hierarchy -output [file join $out ltcm_manager.mapped.v]
}
