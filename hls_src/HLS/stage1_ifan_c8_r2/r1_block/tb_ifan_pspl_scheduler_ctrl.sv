module tb_ifan_pspl_scheduler_ctrl;
    reg aclk = 0;
    reg aresetn = 0;
    reg [127:0] cmd = 0;
    reg cmd_valid = 0;
    wire cmd_ready;
    wire [31:0] awaddr, wdata, araddr;
    wire [2:0] awprot, arprot;
    wire awvalid, wvalid, bready, arvalid, rready;
    wire [3:0] wstrb;
    reg awready=0, wready=0, bvalid=0, arready=0, rvalid=0;
    reg [1:0] bresp=0, rresp=0;
    reg [31:0] rdata=0;
    wire done, error;
    integer errors=0;
    always #5 aclk=~aclk;
    ifan_axi_sequencer #(.POLL_LIMIT(4)) dut(
        .aclk(aclk),.aresetn(aresetn),
        .s_axis_cmd_tdata(cmd),.s_axis_cmd_tvalid(cmd_valid),.s_axis_cmd_tready(cmd_ready),
        .m_axi_awaddr(awaddr),.m_axi_awprot(awprot),.m_axi_awvalid(awvalid),.m_axi_awready(awready),
        .m_axi_wdata(wdata),.m_axi_wstrb(wstrb),.m_axi_wvalid(wvalid),.m_axi_wready(wready),
        .m_axi_bresp(bresp),.m_axi_bvalid(bvalid),.m_axi_bready(bready),
        .m_axi_araddr(araddr),.m_axi_arprot(arprot),.m_axi_arvalid(arvalid),.m_axi_arready(arready),
        .m_axi_rdata(rdata),.m_axi_rresp(rresp),.m_axi_rvalid(rvalid),.m_axi_rready(rready),
        .window_done(done),.error(error));
    task fail(input [255:0] message); begin $display("FAIL: %0s",message); errors=errors+1; end endtask
    task tick; begin @(posedge aclk); #1; end endtask
    task push(input [31:0] addr,input [31:0] value,input [31:0] mask,input poll,input last);
        begin
            while (!cmd_ready) tick();
            @(negedge aclk); cmd={30'd0,last,poll,mask,value,addr}; cmd_valid=1;
            tick(); @(negedge aclk); cmd_valid=0;
        end
    endtask
    initial begin
        repeat(2) tick(); aresetn=1; tick();
        push(32'h100,32'h12345678,32'hffffffff,0,0);
        #1; if(!awvalid||!wvalid||awaddr!=32'h100||wdata!=32'h12345678||wstrb!=4'hf) fail("write channel payload/handshake");
        awready=1; wready=0; tick(); @(negedge aclk); awready=0; wready=1; tick(); @(negedge aclk); wready=0;
        #1; if(!bready) fail("write response must be awaited after both address/data handshakes");
        bvalid=1; tick(); @(negedge aclk); bvalid=0; #1; if(done||error) fail("non-final write must not finish a window");
        push(32'h104,32'h1,32'h1,1,1);
        #1; if(!arvalid||araddr!=32'h104) fail("poll-read address");
        arready=1; tick(); @(negedge aclk); arready=0; rdata=0; rvalid=1;
        tick(); @(negedge aclk); rvalid=0; #1; if(!arvalid) fail("poll must retry when status mask does not match");
        arready=1; tick(); @(negedge aclk); arready=0; rdata=1; rvalid=1;
        tick(); @(negedge aclk); rvalid=0; #1; if(!done||error) fail("last poll match must pulse window_done");
        tick(); #1; if(done) fail("window_done must be one cycle");
        push(32'h108,32'hffffffff,32'hffffffff,0,1);
        awready=1; wready=1; tick(); @(negedge aclk); awready=0; wready=0; bresp=2'b10; bvalid=1;
        tick(); @(negedge aclk); bvalid=0; #1; if(!error||cmd_ready) fail("AXI write error must stop command intake");
        $display("PASS: AXI command sequencer write, poll, done, and error handling");
        if(errors) $fatal(1,"errors=%0d",errors);
        $finish;
    end
endmodule
