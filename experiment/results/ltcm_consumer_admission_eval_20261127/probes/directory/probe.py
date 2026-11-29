import sst
probe=sst.Component("probe","ltcmprobe.Probe")
probe.setSubComponent("manager","golem.LTCMManager")
