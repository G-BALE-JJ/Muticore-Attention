"""Vanadis host for the optional Prefill submission experiment."""
import sst


def connect(name, a, a_port, b, b_port):
    link = sst.Link(name)
    link.connect((a, a_port, "1ns"), (b, b_port, "1ns"))


def attach(driver, guest):
    cpu = sst.Component("prefill_host", "vanadis.dbg_VanadisCPU")
    cpu.addParams({"clock": "1GHz", "core_id": 0, "hardware_threads": 1})
    decoder = cpu.setSubComponent("decoder", "vanadis.VanadisRISCV64Decoder", 0)
    decoder.setSubComponent("os_handler", "vanadis.VanadisRISCV64OSHandler")
    decoder.setSubComponent("branch_unit", "vanadis.VanadisBasicBranchUnit")
    lsq = cpu.setSubComponent("lsq", "vanadis.VanadisBasicLoadStoreQueue")
    data = lsq.setSubComponent("memory_interface", "memHierarchy.standardInterface")
    inst = cpu.setSubComponent("mem_interface_inst", "memHierarchy.standardInterface")
    rocc = cpu.setSubComponent("rocc", "hybrid.PrefillRoCC", 0)
    connect("prefill_command", rocc, "prefill", driver, "prefill_submit")

    os = sst.Component("prefill_host_os", "vanadis.VanadisNodeOS")
    os.addParams({"cores": 1, "hardwareThreadCount": 1, "page_size": 4096,
                  "physMemSize": "32MiB", "useMMU": True,
                  "process0.exe": str(guest), "process0.argc": 1,
                  "process0.arg0": "prefill_guest"})
    mmu = os.setSubComponent("mmu", "mmu.simpleMMU")
    mmu.addParams({"num_cores": 1, "num_threads": 1, "page_size": 4096})
    os_memory = os.setSubComponent("mem_interface", "memHierarchy.standardInterface")
    connect("prefill_host_syscalls", cpu, "os_link", os, "core0")

    bus = sst.Component("prefill_host_bus", "memHierarchy.Bus")
    bus.addParams({"bus_frequency": "1GHz"})
    for index, (port, interface) in enumerate((("dtlb", data), ("itlb", inst))):
        wrapper = sst.Component("prefill_host_" + port, "mmu.tlb_wrapper")
        wrapper.addParam("exe", port == "itlb")
        tlb = wrapper.setSubComponent("tlb", "mmu.simpleTLB")
        tlb.addParams({"num_hardware_threads": 1, "num_tlb_entries_per_thread": 64,
                       "tlb_set_size": 4, "hitLatency": 1})
        connect("prefill_host_translate_" + port, tlb, "mmu", mmu, "core0." + port)
        connect("prefill_host_cpu_" + port, interface, "lowlink", wrapper, "cpu_if")
        connect("prefill_host_bus_" + port, wrapper, "cache_if", bus, f"highlink{index}")
    connect("prefill_host_bus_os", os_memory, "lowlink", bus, "highlink2")

    cache = sst.Component("prefill_host_cache", "memHierarchy.Cache")
    cache.addParams({"cache_frequency": "1GHz", "access_latency_cycles": 2,
                     "cache_size": "32KiB", "associativity": 8, "cache_line_size": 64,
                     "coherence_protocol": "MESI", "L1": 1})
    high = cache.setSubComponent("highlink", "memHierarchy.MemLink")
    low = cache.setSubComponent("lowlink", "memHierarchy.MemLink")
    connect("prefill_host_bus_cache", bus, "lowlink0", high, "port")

    memory = sst.Component("prefill_host_memory", "memHierarchy.MemController")
    memory.addParams({"clock": "1GHz", "backing": "malloc", "addr_range_end": (32 << 20) - 1})
    controller = memory.setSubComponent("highlink", "memHierarchy.MemLink")
    backend = memory.setSubComponent("backend", "memHierarchy.simpleMem")
    backend.addParams({"mem_size": "32MiB", "access_time": "30ns"})
    connect("prefill_host_cache_memory", low, "port", controller, "port")
