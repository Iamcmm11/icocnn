`timescale 1ns/1ps
module tb_v19_integrated;
    localparam int WORDS = 11520;
    localparam int RAM_WORDS = 524288;
    localparam int FEATURE_SLOT = 'h40000000;
    localparam int MAX_CASES = 16;
    localparam int MAX_DESCRIPTORS = 4096;
    localparam int OUTPUT_TIMEOUT = 125000000;

    bit aclk = 0;
    always #2.5 aclk = ~aclk;
    bit aresetn = 0;
    wire window_done, error;
    logic [127:0] S_AXIS_0_tdata = 0;
    logic S_AXIS_0_tvalid = 0;
    wire S_AXIS_0_tready;

    wire [31:0] M_AXI_DDR_awaddr, M_AXI_DDR_araddr, M_AXI_DDR_wdata;
    wire [7:0] M_AXI_DDR_awlen, M_AXI_DDR_arlen;
    wire [1:0] M_AXI_DDR_awburst, M_AXI_DDR_arburst;
    wire [2:0] M_AXI_DDR_awsize, M_AXI_DDR_arsize;
    wire [3:0] M_AXI_DDR_wstrb;
    wire M_AXI_DDR_awvalid, M_AXI_DDR_arvalid, M_AXI_DDR_wvalid, M_AXI_DDR_wlast;
    wire M_AXI_DDR_rready, M_AXI_DDR_bready;
    wire M_AXI_DDR_awready, M_AXI_DDR_arready, M_AXI_DDR_wready;
    logic [31:0] M_AXI_DDR_rdata = 0;
    logic M_AXI_DDR_rlast = 0, M_AXI_DDR_rvalid = 0, M_AXI_DDR_bvalid = 0;

    logic [31:0] S_AXI_FEATURE_awaddr = 0, S_AXI_FEATURE_wdata = 0;
    logic [7:0] S_AXI_FEATURE_awlen = 0;
    logic S_AXI_FEATURE_awvalid = 0, S_AXI_FEATURE_wvalid = 0, S_AXI_FEATURE_wlast = 0;
    wire S_AXI_FEATURE_awready, S_AXI_FEATURE_wready, S_AXI_FEATURE_bvalid;
    wire [1:0] S_AXI_FEATURE_bresp;

    ifan_pl_wrapper dut (
        .aclk(aclk), .aresetn(aresetn), .window_done(window_done), .error(error),
        .S_AXIS_0_tdata(S_AXIS_0_tdata), .S_AXIS_0_tvalid(S_AXIS_0_tvalid), .S_AXIS_0_tready(S_AXIS_0_tready),
        .M_AXI_DDR_awaddr(M_AXI_DDR_awaddr), .M_AXI_DDR_awlen(M_AXI_DDR_awlen),
        .M_AXI_DDR_awburst(M_AXI_DDR_awburst), .M_AXI_DDR_awsize(M_AXI_DDR_awsize),
        .M_AXI_DDR_awvalid(M_AXI_DDR_awvalid), .M_AXI_DDR_awready(M_AXI_DDR_awready),
        .M_AXI_DDR_wdata(M_AXI_DDR_wdata), .M_AXI_DDR_wstrb(M_AXI_DDR_wstrb),
        .M_AXI_DDR_wlast(M_AXI_DDR_wlast), .M_AXI_DDR_wvalid(M_AXI_DDR_wvalid),
        .M_AXI_DDR_wready(M_AXI_DDR_wready),
        .M_AXI_DDR_bresp(2'b00), .M_AXI_DDR_bvalid(M_AXI_DDR_bvalid), .M_AXI_DDR_bready(M_AXI_DDR_bready),
        .M_AXI_DDR_araddr(M_AXI_DDR_araddr), .M_AXI_DDR_arlen(M_AXI_DDR_arlen),
        .M_AXI_DDR_arburst(M_AXI_DDR_arburst), .M_AXI_DDR_arsize(M_AXI_DDR_arsize),
        .M_AXI_DDR_arvalid(M_AXI_DDR_arvalid), .M_AXI_DDR_arready(M_AXI_DDR_arready),
        .M_AXI_DDR_rdata(M_AXI_DDR_rdata), .M_AXI_DDR_rresp(2'b00),
        .M_AXI_DDR_rlast(M_AXI_DDR_rlast), .M_AXI_DDR_rvalid(M_AXI_DDR_rvalid), .M_AXI_DDR_rready(M_AXI_DDR_rready),
        .S_AXI_FEATURE_awaddr(S_AXI_FEATURE_awaddr), .S_AXI_FEATURE_awlen(S_AXI_FEATURE_awlen),
        .S_AXI_FEATURE_awsize(3'd2), .S_AXI_FEATURE_awburst(2'b01),
        .S_AXI_FEATURE_awcache(4'b0), .S_AXI_FEATURE_awlock(1'b0),
        .S_AXI_FEATURE_awprot(3'b0), .S_AXI_FEATURE_awqos(4'b0),
        .S_AXI_FEATURE_awvalid(S_AXI_FEATURE_awvalid), .S_AXI_FEATURE_awready(S_AXI_FEATURE_awready),
        .S_AXI_FEATURE_wdata(S_AXI_FEATURE_wdata), .S_AXI_FEATURE_wstrb(4'b1111),
        .S_AXI_FEATURE_wlast(S_AXI_FEATURE_wlast), .S_AXI_FEATURE_wvalid(S_AXI_FEATURE_wvalid),
        .S_AXI_FEATURE_wready(S_AXI_FEATURE_wready),
        .S_AXI_FEATURE_bresp(S_AXI_FEATURE_bresp), .S_AXI_FEATURE_bvalid(S_AXI_FEATURE_bvalid),
        .S_AXI_FEATURE_bready(1'b1),
        .S_AXI_FEATURE_araddr(32'b0), .S_AXI_FEATURE_arlen(8'b0),
        .S_AXI_FEATURE_arsize(3'd2), .S_AXI_FEATURE_arburst(2'b01), .S_AXI_FEATURE_arcache(4'b0),
        .S_AXI_FEATURE_arlock(1'b0), .S_AXI_FEATURE_arprot(3'b0), .S_AXI_FEATURE_arqos(4'b0),
        .S_AXI_FEATURE_arvalid(1'b0), .S_AXI_FEATURE_rready(1'b1)
    );

    logic [31:0] ddr [0:RAM_WORDS-1];
    logic [31:0] features [0:MAX_CASES*WORDS-1];
    logic [31:0] reference [0:MAX_CASES*WORDS-1];
    logic [127:0] descriptors [0:MAX_DESCRIPTORS-1];
    logic [31:0] read_addr = 0, write_addr = 0;
    int read_size = 0, write_size = 0, read_left = 0, write_left = 0;
    bit read_increment = 0, write_increment = 0;
    bit stall = 0;
    int cycle = 0, last_write_response = 0, written_words = 0;
    int reads = 0, writes = 0, done_count = 0;
    assign M_AXI_DDR_arready = aresetn && read_left == 0 && !M_AXI_DDR_rvalid && (!stall || cycle % 11 > 2);
    assign M_AXI_DDR_awready = aresetn && write_left == 0 && !M_AXI_DDR_bvalid && (!stall || cycle % 13 > 3);
    assign M_AXI_DDR_wready = aresetn && write_left != 0 && (!stall || cycle % 7 > 1);

    always @(posedge aclk) begin
        cycle <= cycle + 1;
        if (aresetn) begin
            if (error) $fatal(1, "AXI descriptor sequencer reported an error");
            if (window_done) done_count <= done_count + 1;
            if (M_AXI_DDR_arvalid && M_AXI_DDR_arready) begin
                if (M_AXI_DDR_arburst > 1 || M_AXI_DDR_arsize > 2)
                    $fatal(1, "Unsupported DDR read burst");
                read_addr <= M_AXI_DDR_araddr;
                read_left <= int'(M_AXI_DDR_arlen) + 1;
                read_size <= 1 << M_AXI_DDR_arsize;
                read_increment <= M_AXI_DDR_arburst == 1;
                reads <= reads + 1;
            end
            if (M_AXI_DDR_rvalid && M_AXI_DDR_rready) M_AXI_DDR_rvalid <= 0;
            if (read_left != 0 && (!M_AXI_DDR_rvalid || M_AXI_DDR_rready) && (!stall || cycle % 5 > 0)) begin
                if ((read_addr >> 2) >= RAM_WORDS || $isunknown(ddr[read_addr >> 2]))
                    $fatal(1, "Read from uninitialized DDR address %08h", read_addr);
                M_AXI_DDR_rdata <= ddr[read_addr >> 2];
                M_AXI_DDR_rlast <= (read_left == 1);
                M_AXI_DDR_rvalid <= 1;
                read_left <= read_left - 1;
                if (read_increment) read_addr <= read_addr + read_size;
            end
            if (M_AXI_DDR_awvalid && M_AXI_DDR_awready) begin
                if (M_AXI_DDR_awburst > 1 || M_AXI_DDR_awsize > 2)
                    $fatal(1, "Unsupported DDR write burst");
                write_addr <= M_AXI_DDR_awaddr;
                write_left <= int'(M_AXI_DDR_awlen) + 1;
                write_size <= 1 << M_AXI_DDR_awsize;
                write_increment <= M_AXI_DDR_awburst == 1;
                writes <= writes + 1;
            end
            if (M_AXI_DDR_bvalid && M_AXI_DDR_bready) begin
                M_AXI_DDR_bvalid <= 0;
                last_write_response <= cycle;
            end
            if (M_AXI_DDR_wvalid && M_AXI_DDR_wready) begin
                if ((write_addr >> 2) >= RAM_WORDS || M_AXI_DDR_wlast !== (write_left == 1))
                    $fatal(1, "Bad DDR write burst at %08h", write_addr);
                for (int lane = 0; lane < 4; lane++)
                    if (M_AXI_DDR_wstrb[lane]) ddr[write_addr >> 2][8*lane+:8] <= M_AXI_DDR_wdata[8*lane+:8];
                if (M_AXI_DDR_wstrb == 4'b1111) written_words <= written_words + 1;
                write_left <= write_left - 1;
                if (write_increment) write_addr <= write_addr + write_size;
                if (write_left == 1) M_AXI_DDR_bvalid <= 1;
            end
        end
    end

    task automatic upload_feature(input int case_index);
        S_AXI_FEATURE_awvalid = 0;
        for (int base = 0; base < WORDS; base += 128) begin
            @(negedge aclk);
            S_AXI_FEATURE_awaddr = FEATURE_SLOT + 4 * base;
            S_AXI_FEATURE_awlen = 8'd127;
            S_AXI_FEATURE_awvalid = 1;
            do @(posedge aclk); while (!S_AXI_FEATURE_awready);
            @(negedge aclk);
            S_AXI_FEATURE_awvalid = 0;
            for (int beat = 0; beat < 128; beat++) begin
                S_AXI_FEATURE_wdata = features[case_index * WORDS + base + beat];
                S_AXI_FEATURE_wlast = (beat == 127);
                S_AXI_FEATURE_wvalid = 1;
                do @(posedge aclk); while (!S_AXI_FEATURE_wready);
                @(negedge aclk);
            end
            S_AXI_FEATURE_wvalid = 0;
            do @(posedge aclk); while (!S_AXI_FEATURE_bvalid);
            if (S_AXI_FEATURE_bresp !== 2'b00) $fatal(1, "Feature preload failed at %08h", S_AXI_FEATURE_awaddr);
        end
    endtask

    task automatic run_window(input int index, start, count, output_addr, valid_frames,
                             reset_history, use_stall, input string label);
        int begin_cycle, previous_writes, previous_reads, previous_done, previous_words, mismatches, dump;
        stall = use_stall != 0;
        upload_feature(index);
        @(negedge aclk);
        previous_done = done_count;
        previous_reads = reads;
        previous_writes = writes;
        previous_words = written_words;
        begin_cycle = 0;
        for (int offset = 0; offset < count; offset++) begin
            S_AXIS_0_tdata = descriptors[start + offset];
            S_AXIS_0_tvalid = 1;
            do @(posedge aclk); while (!S_AXIS_0_tready);
            if (offset == 0) begin_cycle = cycle;
            @(negedge aclk);
        end
        S_AXIS_0_tvalid = 0;
        while (done_count == previous_done) @(negedge aclk);
        if (last_write_response < begin_cycle || written_words - previous_words != WORDS)
            $fatal(1, "Incomplete output writeback: %s wrote %0d words", label, written_words - previous_words);
        mismatches = 0;
        dump = $fopen({`V19_FIXTURE_PATH, "/rtl_", label, ".mem"}, "w");
        if (!dump) $fatal(1, "Cannot write RTL results for %s", label);
        for (int word_index = 0; word_index < WORDS; word_index++) begin
            if ($isunknown(ddr[(output_addr >> 2) + word_index]))
                $fatal(1, "%s has an undefined output word at %0d", label, word_index);
            if (ddr[(output_addr >> 2) + word_index] !== reference[index * WORDS + word_index]) mismatches++;
            $fdisplay(dump, "%08h", ddr[(output_addr >> 2) + word_index]);
        end
        $fclose(dump);
        $display("V19_WINDOW %s valid=%0d reset=%0d stall=%0d cycles_write_response=%0d cycles_done=%0d read_bursts=%0d write_bursts=%0d words=%0d mismatches=%0d",
                 label, valid_frames, reset_history, use_stall, last_write_response - begin_cycle + 1,
                 cycle - begin_cycle, reads - previous_reads, writes - previous_writes,
                 written_words - previous_words, mismatches);
    endtask

    initial begin
        int cases_file, case_count, fields, start, count, out_addr, valid_frames, reset_history, use_stall;
        string label;
        $readmemh({`V19_FIXTURE_PATH, "/ddr.mem"}, ddr);
        $readmemh({`V19_FIXTURE_PATH, "/features.mem"}, features);
        $readmemh({`V19_FIXTURE_PATH, "/reference.mem"}, reference);
        $readmemh({`V19_FIXTURE_PATH, "/descriptors.mem"}, descriptors);
        cases_file = $fopen({`V19_FIXTURE_PATH, "/cases.txt"}, "r");
        if (!cases_file || $fscanf(cases_file, "%d", case_count) != 1 || case_count > MAX_CASES)
            $fatal(1, "Missing transaction fixtures");
        repeat (32) @(negedge aclk);
        aresetn = 1;
        repeat (32) @(negedge aclk);
        for (int index = 0; index < case_count; index++) begin
            fields = $fscanf(cases_file, "%s %d %d %h %d %d %d", label, start, count, out_addr,
                             valid_frames, reset_history, use_stall);
            if (fields != 7 || count <= 0 || start + count > MAX_DESCRIPTORS)
                $fatal(1, "Malformed transaction row %0d", index);
            run_window(index, start, count, out_addr, valid_frames, reset_history, use_stall, label);
        end
        $fclose(cases_file);
        $display("V19_INTEGRATED_COMPLETE cases=%0d", case_count);
        $finish;
    end

    initial begin
        repeat (OUTPUT_TIMEOUT) @(posedge aclk);
        $fatal(1, "Integrated simulation exceeded %0d clocks", OUTPUT_TIMEOUT);
    end
endmodule
