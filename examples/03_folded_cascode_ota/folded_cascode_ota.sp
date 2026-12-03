* Folded-Cascode Differential OTA (TSMC 65nm CRN65LP)
.subckt folded_cascode_ota vinp vinn voutp voutn vbp1 vbn1 vbn2 VDD VSS
M0 ntail vbp1 VDD VDD pch l=65n w=1600n m=1
M1 net_fn vinp ntail VDD pch l=65n w=1600n m=1
M2 net_fp vinn ntail VDD pch l=65n w=1600n m=1
M3 net_fn vbn1 VSS VSS nch l=65n w=800n m=1
M4 net_fp vbn1 VSS VSS nch l=65n w=800n m=1
M5 voutn vbn2 net_fn VSS nch l=65n w=800n m=1
M6 voutp vbn2 net_fp VSS nch l=65n w=800n m=1
M7 voutn vbp1 VDD VDD pch l=65n w=800n m=1
M8 voutp vbp1 VDD VDD pch l=65n w=800n m=1
.ends folded_cascode_ota
