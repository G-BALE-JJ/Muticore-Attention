// Directory-read to byte-bound check. The common request-end adder is upstream.
module ltcm_length_bounds #(
    parameter PAGE_BITS = 12,
    parameter SEGMENTS = 4,
    parameter ENCODE_TAIL = 0,
    parameter BALANCED_SUM = 1,
    parameter FRAME_BITS = 21 - PAGE_BITS,
    parameter SEGMENT_COUNT_BITS = $clog2(SEGMENTS + 1)
) (
    input [21:0] request_last_byte,
    input [20:0] object_last_byte,
    input [PAGE_BITS-1:0] tail_padding,
    input [SEGMENT_COUNT_BITS-1:0] segment_count,
    input [SEGMENTS*FRAME_BITS-1:0] frame_counts_minus_one,
    output access_valid
);
    wire [20:0] last_byte;
    generate
        if (ENCODE_TAIL) begin : tail_bounds
            wire [FRAME_BITS:0] page_count;
            wire [FRAME_BITS-1:0] last_page = page_count - 1'b1;
            if (BALANCED_SUM) begin : tree
                localparam LEAVES = 1 << $clog2(SEGMENTS);
                wire [FRAME_BITS:0] sums [1:2*LEAVES-1];
                genvar leaf, node;
                for (leaf = 0; leaf < LEAVES; leaf = leaf + 1) begin : leaf_sum
                    if (leaf < SEGMENTS)
                        assign sums[LEAVES+leaf] = leaf < segment_count ?
                            {1'b0, frame_counts_minus_one[leaf*FRAME_BITS +: FRAME_BITS]} + 1'b1 : 0;
                    else
                        assign sums[LEAVES+leaf] = 0;
                end
                for (node = 1; node < LEAVES; node = node + 1) begin : node_sum
                    assign sums[node] = sums[2*node] + sums[2*node+1];
                end
                assign page_count = sums[1];
            end else begin : serial
                reg [FRAME_BITS:0] accumulated;
                integer i;
                always @* begin
                    accumulated = 0;
                    for (i = 0; i < SEGMENTS; i = i + 1) begin
                        if (i < segment_count)
                            accumulated = accumulated + frame_counts_minus_one[i*FRAME_BITS +: FRAME_BITS] + 1'b1;
                    end
                end
                assign page_count = accumulated;
            end
            assign last_byte = {last_page, ~tail_padding};
        end else begin : byte_bounds
            assign last_byte = object_last_byte;
        end
    endgenerate

    assign access_valid = segment_count != 0 && request_last_byte <= {1'b0, last_byte};
endmodule
