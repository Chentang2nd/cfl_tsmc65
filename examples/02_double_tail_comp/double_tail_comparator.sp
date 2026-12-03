* 12-Transistor Double-Tail Dynamic Comparator (TSMC 65nm CRN65LP)
.subckt double_tail_comparator vinp vinn voutp voutn clk clkb VDD VSS
MT1 net0 clk VSS VSS nch l=65n w=400n m=1
M1 net3 vinp net0 VSS nch l=65n w=400n m=1
M2 net1 vinn net0 VSS nch l=65n w=400n m=1
M9 voutp net3 VSS VSS nch l=65n w=400n m=1
M10 voutn net1 VSS VSS nch l=65n w=400n m=1
M7 voutp voutn VSS VSS nch l=65n w=400n m=1
M8 voutn voutp VSS VSS nch l=65n w=400n m=1
M3 net3 clk VDD VDD pch l=65n w=400n m=1
M4 net1 clk VDD VDD pch l=65n w=400n m=1
M5 voutp voutn net2 VDD pch l=65n w=400n m=1
M6 voutn voutp net2 VDD pch l=65n w=400n m=1
MT2 net2 clkb VDD VDD pch l=65n w=400n m=1
.ends double_tail_comparator
