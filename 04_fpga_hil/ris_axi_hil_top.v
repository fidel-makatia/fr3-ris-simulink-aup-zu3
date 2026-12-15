`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Module: ris_axi_hil_top
// Description:
//   AXI4-Lite Hardware-in-the-Loop (HIL) & 8-Lane Column-Driver SPI Wrapper
//   around Simulink HDL Coder's `RIS_Controller_DUT` on Real Digital AUP-ZU3
//   (Zynq UltraScale+ XCZU3EG-2SFVC784E, 200 MHz PL clock).
//
//   AXI4-Lite Register Map (Base = 0x8000_0000 via M_AXI_HPM0_LPD):
//     0x00 [RW] CTRL / STATUS : Write bit[0]=1 starts 256-element burst.
//                               Read = {16'h6025, 13'd0, frame_done, spi_busy, core_busy}
//     0x04 [RW] GX_GY         : {gy_q13[15:0], gx_q13[15:0]}
//     0x08 [RW] GQ_BIAS       : {bias_q13[15:0], gquad_q15[15:0]}
//     0x0C [RO] HW_CYCLES     : Exact PL clock cycles from start pulse to 256th valid_out
//     0x10 [RO] GAMMA_SUM_RE  : Signed 32-bit sum of Re(Gamma_s) (Q14) over 256 cells
//     0x14 [RO] GAMMA_SUM_IM  : Signed 32-bit sum of Im(Gamma_s) (Q14) over 256 cells
//     0x18 [RO] FRAME_SPI_MON : {frame_count[15:0], spi_shift_bus[7:0], 5'd0, spi_le, spi_cs_n, spi_sclk}
//     0x40..0x7C [RO] STATE_BITMAP[0..15] : 16 x 32-bit words packing all 256 x 2-bit states
//                                           word[w][2*k +: 2] = state of element (16*w + k)
//////////////////////////////////////////////////////////////////////////////////

module ris_axi_hil_top #(
    parameter integer C_S_AXI_DATA_WIDTH = 32,
    parameter integer C_S_AXI_ADDR_WIDTH = 8
)(
    input  wire                                S_AXI_ACLK,
    input  wire                                S_AXI_ARESETN,

    input  wire [C_S_AXI_ADDR_WIDTH-1:0]       S_AXI_AWADDR,
    input  wire [2:0]                          S_AXI_AWPROT,
    input  wire                                S_AXI_AWVALID,
    output reg                                 S_AXI_AWREADY,

    input  wire [C_S_AXI_DATA_WIDTH-1:0]       S_AXI_WDATA,
    input  wire [(C_S_AXI_DATA_WIDTH/8)-1:0]   S_AXI_WSTRB,
    input  wire                                S_AXI_WVALID,
    output reg                                 S_AXI_WREADY,

    output reg  [1:0]                          S_AXI_BRESP,
    output reg                                 S_AXI_BVALID,
    input  wire                                S_AXI_BREADY,

    input  wire [C_S_AXI_ADDR_WIDTH-1:0]       S_AXI_ARADDR,
    input  wire [2:0]                          S_AXI_ARPROT,
    input  wire                                S_AXI_ARVALID,
    output reg                                 S_AXI_ARREADY,

    output reg  [C_S_AXI_DATA_WIDTH-1:0]       S_AXI_RDATA,
    output reg  [1:0]                          S_AXI_RRESP,
    output reg                                 S_AXI_RVALID,
    input  wire                                S_AXI_RREADY,

    output wire [3:0]                          led
);

    // Control & stimulus registers
    reg signed [15:0] reg_gx_q13;
    reg signed [15:0] reg_gy_q13;
    reg signed [15:0] reg_gq_q15;
    reg signed [15:0] reg_bias_q13;

    reg        start_pulse;
    reg        core_busy;
    reg        frame_done;
    reg [8:0]  issue_cnt;     // 0..256
    reg [8:0]  retire_cnt;    // 0..256
    reg [31:0] cycle_counter;
    reg [31:0] latched_cycles;
    reg [15:0] frame_count;

    reg signed [31:0] acc_gamma_re;
    reg signed [31:0] acc_gamma_im;

    // 256 x 2-bit packed state array (16 x 32-bit words)
    reg [31:0] state_words [0:15];
    integer wi;

    // 8-lane SPI column-driver shift engine (shifts 512 bits across 8 parallel MOSI lanes = 64 SPI clocks)
    reg        spi_busy;
    reg [7:0]  spi_tick_cnt;
    reg        spi_sclk;
    reg        spi_cs_n;
    reg        spi_le;
    reg [7:0]  spi_mosi;

    // Heartbeat counter for AUP-ZU3 LED[0]
    reg [25:0] hb_cnt;
    always @(posedge S_AXI_ACLK) begin
        if (!S_AXI_ARESETN)
            hb_cnt <= 26'd0;
        else
            hb_cnt <= hb_cnt + 26'd1;
    end

    // DUT wires
    wire               dut_valid_in  = core_busy && (issue_cnt < 9'd256);
    wire [7:0]         dut_elem_idx  = issue_cnt[7:0];
    wire               dut_ce_out;
    wire               dut_valid_out;
    wire [7:0]         dut_elem_out;
    wire [1:0]         dut_state_2bit;
    wire signed [15:0] dut_gamma_re;
    wire signed [15:0] dut_gamma_im;

    // Instantiate Simulink HDL Coder generated Verilog module
    RIS_Controller_DUT u_simulink_ris_dut (
        .clk          (S_AXI_ACLK),
        .rst_n        (S_AXI_ARESETN),
        .clk_enable   (1'b1),
        .valid_in     (dut_valid_in),
        .elem_idx     (dut_elem_idx),
        .gx_lin       (reg_gx_q13),
        .gy_lin       (reg_gy_q13),
        .g_quad       (reg_gq_q15),
        .phase_bias   (reg_bias_q13),
        .ce_out       (dut_ce_out),
        .valid_out    (dut_valid_out),
        .elem_idx_out (dut_elem_out),
        .state_2bit   (dut_state_2bit),
        .gamma_re_q14 (dut_gamma_re),
        .gamma_im_q14 (dut_gamma_im)
    );

    // Burst sequencer, cycle timer, and 256-cell bitmap capture
    always @(posedge S_AXI_ACLK) begin
        if (!S_AXI_ARESETN) begin
            core_busy      <= 1'b0;
            frame_done     <= 1'b0;
            issue_cnt      <= 9'd0;
            retire_cnt     <= 9'd0;
            cycle_counter  <= 32'd0;
            latched_cycles <= 32'd0;
            frame_count    <= 16'd0;
            acc_gamma_re   <= 32'sd0;
            acc_gamma_im   <= 32'sd0;
            spi_busy       <= 1'b0;
            spi_tick_cnt   <= 8'd0;
            spi_sclk       <= 1'b0;
            spi_cs_n       <= 1'b1;
            spi_le         <= 1'b0;
            spi_mosi       <= 8'h00;
            for (wi = 0; wi < 16; wi = wi + 1) begin
                state_words[wi] <= 32'h0000_0000;
            end
        end else begin
            spi_le <= 1'b0;

            if (start_pulse && !core_busy) begin
                core_busy     <= 1'b1;
                frame_done    <= 1'b0;
                issue_cnt     <= 9'd0;
                retire_cnt    <= 9'd0;
                cycle_counter <= 32'd0;
                acc_gamma_re  <= 32'sd0;
                acc_gamma_im  <= 32'sd0;
            end else if (core_busy) begin
                cycle_counter <= cycle_counter + 32'd1;

                if (issue_cnt < 9'd256) begin
                    issue_cnt <= issue_cnt + 9'd1;
                end

                if (dut_valid_out) begin
                    state_words[dut_elem_out[7:4]][{dut_elem_out[3:0], 1'b0} +: 2] <= dut_state_2bit;
                    acc_gamma_re <= acc_gamma_re + {{16{dut_gamma_re[15]}}, dut_gamma_re};
                    acc_gamma_im <= acc_gamma_im + {{16{dut_gamma_im[15]}}, dut_gamma_im};

                    if (retire_cnt == 9'd255) begin
                        core_busy      <= 1'b0;
                        frame_done     <= 1'b1;
                        latched_cycles <= cycle_counter + 32'd1;
                        frame_count    <= frame_count + 16'd1;
                        // Kick off 8-lane column-driver SPI frame shift (64 SCLK pulses @ Fclk/2 = 100 MHz)
                        spi_busy       <= 1'b1;
                        spi_tick_cnt   <= 8'd0;
                        spi_cs_n       <= 1'b0;
                        spi_sclk       <= 1'b0;
                    end
                    retire_cnt <= retire_cnt + 9'd1;
                end
            end

            // 8-lane SPI shift engine (streams 8 bits/SCLK across 64 SCLKs = 128 PL cycles)
            if (spi_busy) begin
                spi_sclk <= ~spi_sclk;
                if (!spi_sclk) begin
                    // Drive 8 parallel MOSI lanes from packed state_words
                    spi_mosi <= state_words[spi_tick_cnt[5:2]][{spi_tick_cnt[1:0], 3'b000} +: 8];
                end else begin
                    if (spi_tick_cnt == 8'd63) begin
                        spi_busy <= 1'b0;
                        spi_cs_n <= 1'b1;
                        spi_sclk <= 1'b0;
                        spi_le   <= 1'b1;
                    end else begin
                        spi_tick_cnt <= spi_tick_cnt + 8'd1;
                    end
                end
            end
        end
    end

    // ---------------- AXI4-Lite Write Channel ----------------
    reg [C_S_AXI_ADDR_WIDTH-1:0] awaddr_lat;
    reg aw_captured;
    reg w_captured;
    reg [C_S_AXI_DATA_WIDTH-1:0] wdata_lat;

    always @(posedge S_AXI_ACLK) begin
        if (!S_AXI_ARESETN) begin
            S_AXI_AWREADY <= 1'b0;
            S_AXI_WREADY  <= 1'b0;
            S_AXI_BVALID  <= 1'b0;
            S_AXI_BRESP   <= 2'b00;
            aw_captured   <= 1'b0;
            w_captured    <= 1'b0;
            awaddr_lat    <= {C_S_AXI_ADDR_WIDTH{1'b0}};
            wdata_lat     <= 32'd0;
            reg_gx_q13    <= 16'sd0;
            reg_gy_q13    <= 16'sd0;
            reg_gq_q15    <= 16'sd0;
            reg_bias_q13  <= 16'sd0;
            start_pulse   <= 1'b0;
        end else begin
            start_pulse   <= 1'b0;
            S_AXI_AWREADY <= 1'b0;
            S_AXI_WREADY  <= 1'b0;

            if (!aw_captured && S_AXI_AWVALID && !S_AXI_BVALID) begin
                S_AXI_AWREADY <= 1'b1;
                awaddr_lat    <= S_AXI_AWADDR;
                aw_captured   <= 1'b1;
            end
            if (!w_captured && S_AXI_WVALID && !S_AXI_BVALID) begin
                S_AXI_WREADY <= 1'b1;
                wdata_lat    <= S_AXI_WDATA;
                w_captured   <= 1'b1;
            end

            if (aw_captured && w_captured && !S_AXI_BVALID) begin
                case (awaddr_lat[7:2])
                    6'h00: start_pulse <= wdata_lat[0];
                    6'h01: begin
                        reg_gx_q13 <= wdata_lat[15:0];
                        reg_gy_q13 <= wdata_lat[31:16];
                    end
                    6'h02: begin
                        reg_gq_q15   <= wdata_lat[15:0];
                        reg_bias_q13 <= wdata_lat[31:16];
                    end
                    default: ;
                endcase
                S_AXI_BVALID <= 1'b1;
                S_AXI_BRESP  <= 2'b00;
                aw_captured  <= 1'b0;
                w_captured   <= 1'b0;
            end else if (S_AXI_BVALID && S_AXI_BREADY) begin
                S_AXI_BVALID <= 1'b0;
            end
        end
    end

    // ---------------- AXI4-Lite Read Channel ----------------
    always @(posedge S_AXI_ACLK) begin
        if (!S_AXI_ARESETN) begin
            S_AXI_ARREADY <= 1'b0;
            S_AXI_RVALID  <= 1'b0;
            S_AXI_RRESP   <= 2'b00;
            S_AXI_RDATA   <= 32'd0;
        end else begin
            S_AXI_ARREADY <= 1'b0;
            if (S_AXI_ARVALID && !S_AXI_RVALID) begin
                S_AXI_ARREADY <= 1'b1;
                S_AXI_RVALID  <= 1'b1;
                S_AXI_RRESP   <= 2'b00;
                if (S_AXI_ARADDR[7:6] == 2'b01) begin
                    // 0x40..0x7C -> state_words[0..15]
                    S_AXI_RDATA <= state_words[S_AXI_ARADDR[5:2]];
                end else begin
                    case (S_AXI_ARADDR[7:2])
                        6'h00: S_AXI_RDATA <= {16'h6025, 13'd0, frame_done, spi_busy, core_busy};
                        6'h01: S_AXI_RDATA <= {reg_gy_q13, reg_gx_q13};
                        6'h02: S_AXI_RDATA <= {reg_bias_q13, reg_gq_q15};
                        6'h03: S_AXI_RDATA <= latched_cycles;
                        6'h04: S_AXI_RDATA <= acc_gamma_re;
                        6'h05: S_AXI_RDATA <= acc_gamma_im;
                        6'h06: S_AXI_RDATA <= {frame_count, spi_mosi, 5'd0, spi_le, spi_cs_n, spi_sclk};
                        default: S_AXI_RDATA <= 32'hDEAD_BEEF;
                    endcase
                end
            end else if (S_AXI_RVALID && S_AXI_RREADY) begin
                S_AXI_RVALID <= 1'b0;
            end
        end
    end

    // AUP-ZU3 1.2V Bank 65 User LEDs
    assign led[0] = hb_cnt[25];
    assign led[1] = frame_done;
    assign led[2] = core_busy | spi_busy;
    assign led[3] = state_words[0][1] ^ state_words[8][17];

endmodule
