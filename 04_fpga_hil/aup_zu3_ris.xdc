## Real Digital AUP-ZU3 (xczu3eg-sfvc784-2-e) Physical Constraints
## PL_USER_LED[0..3] sit in 1.2V HP Bank 65 -> LVCMOS12 (AUP-ZU3 Reference Manual Appendix A)
set_property -dict { PACKAGE_PIN AF5 IOSTANDARD LVCMOS12 } [get_ports { led[0] }]
set_property -dict { PACKAGE_PIN AE7 IOSTANDARD LVCMOS12 } [get_ports { led[1] }]
set_property -dict { PACKAGE_PIN AH2 IOSTANDARD LVCMOS12 } [get_ports { led[2] }]
set_property -dict { PACKAGE_PIN AE5 IOSTANDARD LVCMOS12 } [get_ports { led[3] }]

set_false_path -to [get_ports { led[*] }]
