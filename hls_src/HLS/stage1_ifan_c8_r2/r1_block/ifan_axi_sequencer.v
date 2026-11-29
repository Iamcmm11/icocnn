// AXIS command words: [31:0] address, [63:32] value, [95:64] mask,
// bit 96: poll-read instead of write, bit 97: last command in a window.
// Commands enter an external AXIS FIFO; the FSM never starts a new command
// until the previous AXI transaction (including write response) completes.
module ifan_axi_sequencer #(
    parameter integer POLL_LIMIT = 16777216
)(
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF S_AXIS_CMD:M_AXI, ASSOCIATED_RESET aresetn, FREQ_HZ 200000000" *)
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 aclk CLK" *) input wire aclk,
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 aresetn RST" *) input wire aresetn,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 S_AXIS_CMD TDATA" *) input wire [127:0] s_axis_cmd_tdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 S_AXIS_CMD TVALID" *) input wire s_axis_cmd_tvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 S_AXIS_CMD TREADY" *) output wire s_axis_cmd_tready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI AWADDR" *) output wire [31:0] m_axi_awaddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI AWPROT" *) output wire [2:0] m_axi_awprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI AWVALID" *) output wire m_axi_awvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI AWREADY" *) input wire m_axi_awready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI WDATA" *) output wire [31:0] m_axi_wdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI WSTRB" *) output wire [3:0] m_axi_wstrb,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI WVALID" *) output wire m_axi_wvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI WREADY" *) input wire m_axi_wready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI BRESP" *) input wire [1:0] m_axi_bresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI BVALID" *) input wire m_axi_bvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI BREADY" *) output wire m_axi_bready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI ARADDR" *) output wire [31:0] m_axi_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI ARPROT" *) output wire [2:0] m_axi_arprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI ARVALID" *) output wire m_axi_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI ARREADY" *) input wire m_axi_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI RDATA" *) input wire [31:0] m_axi_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI RRESP" *) input wire [1:0] m_axi_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI RVALID" *) input wire m_axi_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI RREADY" *) output wire m_axi_rready,
    output reg window_done, output reg error
);
    localparam IDLE=0, WRITE=1, RESPONSE=2, READ_ADDR=3, READ_DATA=4, FAULT=5;
    reg [2:0] state;
    reg [31:0] addr_q, value_q, mask_q, polls;
    reg last_q, aw_done, w_done;
    assign s_axis_cmd_tready = (state == IDLE) && !error;
    assign m_axi_awaddr = addr_q;
    assign m_axi_wdata = value_q;
    assign m_axi_awprot = 0;
    assign m_axi_arprot = 0;
    assign m_axi_wstrb = 4'hf;
    assign m_axi_awvalid = (state == WRITE) && !aw_done;
    assign m_axi_wvalid = (state == WRITE) && !w_done;
    assign m_axi_bready = state == RESPONSE;
    assign m_axi_araddr = addr_q;
    assign m_axi_arvalid = state == READ_ADDR;
    assign m_axi_rready = state == READ_DATA;
    always @(posedge aclk) begin
        if (!aresetn) begin
            state <= IDLE; window_done <= 0; error <= 0;
            addr_q <= 0; value_q <= 0; mask_q <= 0; polls <= 0;
            last_q <= 0; aw_done <= 0; w_done <= 0;
        end else begin
            window_done <= 0;
            case(state)
                IDLE: if (s_axis_cmd_tvalid) begin
                    addr_q <= s_axis_cmd_tdata[31:0];
                    value_q <= s_axis_cmd_tdata[63:32];
                    mask_q <= s_axis_cmd_tdata[95:64];
                    last_q <= s_axis_cmd_tdata[97];
                    polls <= 0; aw_done <= 0; w_done <= 0;
                    state <= s_axis_cmd_tdata[96] ? READ_ADDR : WRITE;
                end
                WRITE: begin
                    if (m_axi_awvalid && m_axi_awready) aw_done <= 1;
                    if (m_axi_wvalid && m_axi_wready) w_done <= 1;
                    if ((aw_done || m_axi_awready) && (w_done || m_axi_wready)) state <= RESPONSE;
                end
                RESPONSE: if (m_axi_bvalid) begin
                    if (m_axi_bresp != 0) begin error <= 1; state <= FAULT; end
                    else begin state <= IDLE; window_done <= last_q; end
                end
                READ_ADDR: if (m_axi_arready) state <= READ_DATA;
                READ_DATA: if (m_axi_rvalid) begin
                    if (m_axi_rresp != 0 || polls >= POLL_LIMIT) begin error <= 1; state <= FAULT; end
                    else if ((m_axi_rdata & mask_q) == value_q) begin state <= IDLE; window_done <= last_q; end
                    else begin polls <= polls + 1; state <= READ_ADDR; end
                end
                default: state <= FAULT;
            endcase
        end
    end
endmodule
