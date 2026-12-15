`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Cycle-Accurate SystemVerilog Testbench for `ris_axi_hil_top` +
// Simulink HDL Coder `RIS_Controller_DUT.v` (verified via Vivado `xsim`)
//////////////////////////////////////////////////////////////////////////////////

module tb_ris_controller;

    reg         clk = 1'b0;
    reg         rst_n = 1'b0;
    always #2.5 clk = ~clk; // 200 MHz clock (5.0 ns period)

    reg  [7:0]  awaddr  = 8'd0;
    reg         awvalid = 1'b0;
    wire        awready;
    reg  [31:0] wdata   = 32'd0;
    reg  [3:0]  wstrb   = 4'hF;
    reg         wvalid  = 1'b0;
    wire        wready;
    wire [1:0]  bresp;
    wire        bvalid;
    reg         bready  = 1'b1;

    reg  [7:0]  araddr  = 8'd0;
    reg         arvalid = 1'b0;
    wire        arready;
    wire [31:0] rdata;
    wire [1:0]  rresp;
    wire        rvalid;
    reg         rready  = 1'b1;
    wire [3:0]  led;

    ris_axi_hil_top dut (
        .S_AXI_ACLK    (clk),
        .S_AXI_ARESETN (rst_n),
        .S_AXI_AWADDR  (awaddr),
        .S_AXI_AWPROT  (3'b000),
        .S_AXI_AWVALID (awvalid),
        .S_AXI_AWREADY (awready),
        .S_AXI_WDATA   (wdata),
        .S_AXI_WSTRB   (wstrb),
        .S_AXI_WVALID  (wvalid),
        .S_AXI_WREADY  (wready),
        .S_AXI_BRESP   (bresp),
        .S_AXI_BVALID  (bvalid),
        .S_AXI_BREADY  (bready),
        .S_AXI_ARADDR  (araddr),
        .S_AXI_ARPROT  (3'b000),
        .S_AXI_ARVALID (arvalid),
        .S_AXI_ARREADY (arready),
        .S_AXI_RDATA   (rdata),
        .S_AXI_RRESP   (rresp),
        .S_AXI_RVALID  (rvalid),
        .S_AXI_RREADY  (rready),
        .led           (led)
    );

    task axi_write(input [7:0] addr, input [31:0] data);
        begin
            @(posedge clk);
            awaddr  <= addr;
            wdata   <= data;
            awvalid <= 1'b1;
            wvalid  <= 1'b1;
            fork
                begin
                    wait(awready);
                    @(posedge clk);
                    awvalid <= 1'b0;
                end
                begin
                    wait(wready);
                    @(posedge clk);
                    wvalid <= 1'b0;
                end
            join
            wait(bvalid);
            @(posedge clk);
        end
    endtask

    task axi_read(input [7:0] addr, output [31:0] data);
        begin
            @(posedge clk);
            araddr  <= addr;
            arvalid <= 1'b1;
            wait(arready);
            @(posedge clk);
            arvalid <= 1'b0;
            wait(rvalid);
            data = rdata;
            @(posedge clk);
        end
    endtask

    integer fd_stim, fd_gold, fd_out;
    integer wp, k, w, bit_idx, rc;
    integer wp_id, los_d, los_r, gx_i, gy_i, gq_i, bias_i;
    real s_m, xm, ym, zm, snr1, snr2, snr3, snr4, snr5, rsrp1, rsrp2;
    reg [31:0] status_val, hw_cyc, gre_sum, gim_sum, word_val;
    integer gold_row [0:255];
    integer hw_state, total_checked, total_mismatches;
    reg [8*256-1:0] header_line;

    initial begin
        total_checked    = 0;
        total_mismatches = 0;

        repeat (10) @(posedge clk);
        rst_n <= 1'b1;
        repeat (5) @(posedge clk);

        axi_read(8'h00, status_val);
        $display("[XSIM] Initial STATUS = 0x%08x (Magic ID = 0x%04x)", status_val, status_val[31:16]);
        if (status_val[31:16] !== 16'h6025) begin
            $display("[XSIM] ERROR: Unexpected Magic ID!");
            $finish(1);
        end

        fd_stim = $fopen("../../02_sionna_ris/export/trajectory_ris_stimulus.csv", "r");
        fd_gold = $fopen("../../02_sionna_ris/export/golden_states_60x256.csv", "r");
        fd_out  = $fopen("xsim_states_60x256.csv", "w");
        if (fd_stim == 0 || fd_gold == 0) begin
            $display("[XSIM] ERROR: Cannot open stimulus or golden CSV files!");
            $finish(1);
        end

        // Skip CSV header
        rc = $fgets(header_line, fd_stim);

        for (wp = 0; wp < 60; wp = wp + 1) begin
            rc = $fscanf(fd_stim, "%d,%f,%f,%f,%f,%d,%d,%d,%d,%d,%d,%f,%f,%f,%f,%f,%f,%f\n",
                wp_id, s_m, xm, ym, zm, los_d, los_r, gx_i, gy_i, gq_i, bias_i,
                snr1, snr2, snr3, snr4, snr5, rsrp1, rsrp2);

            for (k = 0; k < 255; k = k + 1) begin
                rc = $fscanf(fd_gold, "%d,", gold_row[k]);
            end
            rc = $fscanf(fd_gold, "%d\n", gold_row[255]);

            // Write fixed-point phase gradient registers & trigger 256-element burst
            axi_write(8'h04, {gy_i[15:0], gx_i[15:0]});
            axi_write(8'h08, {bias_i[15:0], gq_i[15:0]});
            axi_write(8'h00, 32'h0000_0001);

            // Poll until both core_busy (bit 0) and spi_busy (bit 1) clear and frame_done (bit 2) asserts
            status_val = 32'd0;
            while (status_val[2] == 1'b0 || status_val[1] == 1'b1 || status_val[0] == 1'b1) begin
                axi_read(8'h00, status_val);
            end

            axi_read(8'h0C, hw_cyc);
            axi_read(8'h10, gre_sum);
            axi_read(8'h14, gim_sum);

            for (w = 0; w < 16; w = w + 1) begin
                axi_read(8'h40 + (w << 2), word_val);
                for (bit_idx = 0; bit_idx < 16; bit_idx = bit_idx + 1) begin
                    hw_state = (word_val >> (2 * bit_idx)) & 32'h3;
                    total_checked = total_checked + 1;
                    if (hw_state !== gold_row[16*w + bit_idx]) begin
                        total_mismatches = total_mismatches + 1;
                        if (total_mismatches <= 5)
                            $display("[XSIM] MISMATCH wp=%0d elem=%0d: hw=%0d gold=%0d",
                                wp, 16*w + bit_idx, hw_state, gold_row[16*w + bit_idx]);
                    end
                    if (16*w + bit_idx < 255)
                        $fwrite(fd_out, "%0d,", hw_state);
                    else
                        $fwrite(fd_out, "%0d\n", hw_state);
                end
            end

            if (wp == 0 || wp == 29 || wp == 59) begin
                $display("[XSIM] Waypoint %02d (s=%.1fm): hw_cycles=%0d, ReSum=%0d, ImSum=%0d",
                    wp, s_m, hw_cyc, $signed(gre_sum), $signed(gim_sum));
            end
        end

        $fclose(fd_stim);
        $fclose(fd_gold);
        $fclose(fd_out);

        $display("[XSIM] SUMMARY: Checked %0d RTL 2-bit decisions, Mismatches = %0d (hw_cycles = %0d)",
            total_checked, total_mismatches, hw_cyc);
        if (total_mismatches == 0 && total_checked == 15360)
            $display("XSIM_BIT_EXACT_PASS");
        else
            $display("XSIM_FAIL");
        $finish;
    end

endmodule
