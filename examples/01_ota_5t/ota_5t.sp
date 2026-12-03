* 5-Transistor Differential OTA (TSMC 65nm CRN65LP)
.subckt ota_5t vinp vinn voutp voutn vbias VDD VSS
M0 ntail vbias VSS VSS nch l=65n w=1600n m=1
M1 voutn vinp ntail VSS nch l=65n w=1600n m=1
M2 voutp vinn ntail VSS nch l=65n w=1600n m=1
M3 voutn voutn VDD VDD pch l=65n w=1600n m=1
M4 voutp voutn VDD VDD pch l=65n w=1600n m=1
.ends ota_5t
