// Control-only PS/PL scheduler for one reusable R1 engine plus one MABA IP.
// The integrator connects the address/control outputs to HLS AXI-Lite
// registers and routes each IP's AXI master to the selected memory buffers.
module ifan_pspl_scheduler_ctrl (
    input  logic        ap_clk,
    input  logic        ap_rst_n,
    input  logic        ap_start,
    output logic        ap_idle,
    output logic        ap_done,
    input  logic [2:0]  valid_frames,
    input  logic        record_reset,
    input  logic [63:0] feature_buf0_addr,
    input  logic [63:0] feature_buf1_addr,
    input  logic [63:0] conv_weight_addr,
    input  logic [63:0] conv_bias_addr,
    input  logic [63:0] temporal_weight_addr,
    input  logic [63:0] temporal_bias_addr,
    input  logic [63:0] norm_gamma_addr,
    input  logic [63:0] norm_beta_addr,
    input  logic [63:0] reorder_addr,
    input  logic [63:0] maba_weight_base_addr,
    input  logic [63:0] maba_output_base_addr,
    output logic        r1_start,
    input  logic        r1_done,
    output logic [2:0]  r1_block_index,
    output logic        r1_apply_relu,
    output logic        r1_reset,
    output logic [2:0]  r1_valid_frames,
    output logic [63:0] r1_input_addr,
    output logic [63:0] r1_output_addr,
    output logic [63:0] r1_conv_weight_addr,
    output logic [63:0] r1_conv_bias_addr,
    output logic [63:0] r1_temporal_weight_addr,
    output logic [63:0] r1_temporal_bias_addr,
    output logic [63:0] r1_norm_gamma_addr,
    output logic [63:0] r1_norm_beta_addr,
    output logic [63:0] r1_reorder_addr,
    output logic        maba_start,
    input  logic        maba_done,
    output logic        maba_reset,
    output logic [2:0]  maba_valid_frames,
    output logic [63:0] maba_input_addr,
    output logic [63:0] maba_weight_addr,
    output logic [63:0] maba_output_addr
);
    typedef enum logic [2:0] {
        IDLE,
        R1_LAUNCH,
        R1_WAIT,
        MABA_LAUNCH,
        MABA_WAIT
    } state_t;

    state_t state;
    logic [2:0] block_index_q;
    logic [2:0] valid_frames_q;
    logic reset_q;
    logic [63:0] buf0_q, buf1_q;
    logic [63:0] conv_weight_q, conv_bias_q;
    logic [63:0] temporal_weight_q, temporal_bias_q;
    logic [63:0] norm_gamma_q, norm_beta_q, reorder_q;
    logic [63:0] maba_weight_q, maba_output_q;

    always_comb begin
        ap_idle = (state == IDLE);
        r1_start = (state == R1_LAUNCH);
        r1_block_index = block_index_q;
        r1_apply_relu = (block_index_q < 3'd4);
        r1_reset = reset_q;
        r1_valid_frames = valid_frames_q;
        r1_input_addr = block_index_q[0] ? buf1_q : buf0_q;
        r1_output_addr = block_index_q[0] ? buf0_q : buf1_q;
        r1_conv_weight_addr = conv_weight_q;
        r1_conv_bias_addr = conv_bias_q;
        r1_temporal_weight_addr = temporal_weight_q;
        r1_temporal_bias_addr = temporal_bias_q;
        r1_norm_gamma_addr = norm_gamma_q;
        r1_norm_beta_addr = norm_beta_q;
        r1_reorder_addr = reorder_q;
        maba_start = (state == MABA_LAUNCH);
        maba_reset = reset_q;
        maba_valid_frames = valid_frames_q;
        // Five serial R1 calls begin in buf0 and finish in buf1.
        maba_input_addr = buf1_q;
        maba_weight_addr = maba_weight_q;
        maba_output_addr = maba_output_q;
    end

    always_ff @(posedge ap_clk) begin
        if (!ap_rst_n) begin
            state <= IDLE;
            ap_done <= 1'b0;
            block_index_q <= 3'd0;
            valid_frames_q <= 3'd0;
            reset_q <= 1'b0;
            buf0_q <= 64'd0;
            buf1_q <= 64'd0;
            conv_weight_q <= 64'd0;
            conv_bias_q <= 64'd0;
            temporal_weight_q <= 64'd0;
            temporal_bias_q <= 64'd0;
            norm_gamma_q <= 64'd0;
            norm_beta_q <= 64'd0;
            reorder_q <= 64'd0;
            maba_weight_q <= 64'd0;
            maba_output_q <= 64'd0;
        end else begin
            ap_done <= 1'b0;
            case (state)
                IDLE: begin
                    if (ap_start) begin
                        block_index_q <= 3'd0;
                        valid_frames_q <= (valid_frames > 3'd6) ? 3'd6 : valid_frames;
                        reset_q <= record_reset;
                        buf0_q <= feature_buf0_addr;
                        buf1_q <= feature_buf1_addr;
                        conv_weight_q <= conv_weight_addr;
                        conv_bias_q <= conv_bias_addr;
                        temporal_weight_q <= temporal_weight_addr;
                        temporal_bias_q <= temporal_bias_addr;
                        norm_gamma_q <= norm_gamma_addr;
                        norm_beta_q <= norm_beta_addr;
                        reorder_q <= reorder_addr;
                        maba_weight_q <= maba_weight_base_addr;
                        maba_output_q <= maba_output_base_addr;
                        state <= R1_LAUNCH;
                    end
                end
                R1_LAUNCH: state <= R1_WAIT;
                R1_WAIT: begin
                    if (r1_done) begin
                        if (block_index_q == 3'd4) begin
                            state <= MABA_LAUNCH;
                        end else begin
                            block_index_q <= block_index_q + 3'd1;
                            state <= R1_LAUNCH;
                        end
                    end
                end
                MABA_LAUNCH: state <= MABA_WAIT;
                MABA_WAIT: begin
                    if (maba_done) begin
                        state <= IDLE;
                        ap_done <= 1'b1;
                    end
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
