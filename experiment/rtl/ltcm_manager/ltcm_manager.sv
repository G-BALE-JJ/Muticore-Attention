// Single-worker LTCM metadata controller. The SRAM data path is external.
// Reserve descriptors stream in order: committed objects, then progress trials.
module ltcm_manager #(
    parameter integer SEGMENTS = 4,
    parameter integer BATCH = 16,
    parameter integer PIN_LIMIT = 64
) (
    input wire clk,
    input wire rst_n,

    input wire reserve_valid,
    output wire reserve_ready,
    input wire [4:0] reserve_count,
    input wire [4:0] progress_count,
    input wire [4:0] reserve_new_count,
    input wire reserve_first_dma,
    input wire [1:0] reserve_mode,
    input wire [9:0] page_headroom,
    input wire [6:0] directory_headroom,
    input wire descriptor_valid,
    output wire descriptor_ready,
    input wire [21:0] descriptor_bytes,
    input wire [3:0] descriptor_segments,
    input wire [2:0] descriptor_use,
    input wire [63:0] descriptor_extend,
    input wire descriptor_borrow,
    output reg grant_valid,
    input wire grant_ready,
    output reg [2:0] grant_status,
    output reg [BATCH*64-1:0] grant_handles,

    input wire pin_valid,
    output wire pin_ready,
    input wire [63:0] pin_handle,
    input wire [21:0] pin_bytes,
    output reg translation_valid,
    input wire translation_ready,
    output reg translation_error,
    output reg [3:0] translation_count,
    output reg [SEGMENTS*21-1:0] translation_addresses,
    output reg [SEGMENTS*22-1:0] translation_bytes,

    input wire close_valid,
    output wire close_ready,
    input wire [63:0] close_handle,
    input wire unpin_valid,
    input wire [63:0] unpin_handle,
    output reg close_error,
    output reg unpin_error,
    output reg free_valid,
    output reg [8:0] free_frame,
    output reg free_directory,
    output wire [9:0] available_pages,
    output wire [9:0] borrowable_pages,
    output wire [6:0] available_entries,
    output wire progress_pending,
    output wire empty
);
    localparam integer FRAMES = 512;
    localparam integer SLOTS = 64;
    localparam integer BATCH_INDEX = $clog2(BATCH);
    localparam integer SEGMENT_INDEX = $clog2(SEGMENTS);

    localparam [2:0] GRANTED = 0, DIRECTORY = 2, PAGES = 3, FRAGMENTED = 4, INVALID = 5;
    localparam [1:0] CHECK = 0, PROTECT = 1, CLAIM = 2;
    localparam [2:0] DMA = 5, OUTPUT_OBJECT = 6;
    localparam [3:0] IDLE = 0, DESCRIPTOR = 1, PREPARE = 2, SINGLE = 3, SCAN = 4,
                     PICK = 5, NEXT = 6, COMMIT = 7, PUBLISH = 8;

    reg [3:0] state;
    reg [FRAMES-1:0] busy, protected_frames;
    reg [SLOTS-1:0] active, closing;
    reg [5:0] protected_entries;
    reg [9:0] protected_page_count;
    reg [9:0] borrowed_pages;
    reg [9:0] used_frames;
    reg [6:0] used_entries;
    reg [35:0] generation [0:SLOTS-1];
    reg [20:0] end_byte [0:SLOTS-1];
    reg [2:0] object_use [0:SLOTS-1];
    reg [3:0] run_count [0:SLOTS-1];
    reg [SEGMENTS*9-1:0] run_first [0:SLOTS-1];
    reg [SEGMENTS*9-1:0] run_pages_minus_one [0:SLOTS-1];
    reg [6:0] pins [0:SLOTS-1];
    reg [6:0] total_pins;

    reg [FRAMES-1:0] trial, candidate;
    reg [9:0] trial_borrowed_pages;
    reg [SLOTS-1:0] trial_slots, extended_slots, committed_slots, new_slots;
    reg [9:0] trial_frames, candidate_frames;
    reg [6:0] new_entries;
    reg [4:0] req_count, trial_count, index, commit_index;
    reg [4:0] expected_new_entries;
    reg [1:0] mode;
    reg [9:0] page_reserve;
    reg mandatory_margin;
    reg [BATCH-1:0] tx_merged;

    reg [5:0] tx_slot [0:BATCH-1];
    reg [20:0] tx_end [0:BATCH-1];
    reg [2:0] tx_use [0:BATCH-1];
    reg [3:0] tx_count [0:BATCH-1];
    reg [SEGMENTS*9-1:0] tx_first [0:BATCH-1], tx_pages_minus_one [0:BATCH-1];
    reg [63:0] tx_handle [0:BATCH-1];

    reg [9:0] allocation_pages, remaining, scan_cursor;
    reg [3:0] segment_limit, picked;
    reg [3:0] existing_runs;
    reg extending, merge_tail;
    reg borrowing;
    reg [5:0] slot;
    reg [21:0] object_bytes, extension_offset;
    reg [2:0] usage;
    reg [8:0] best_first [0:SEGMENTS-1];
    reg [9:0] best_pages [0:SEGMENTS-1];
    reg [2:0] free_word;

    function automatic [5:0] first_slot(input [SLOTS-1:0] mask);
        reg [31:0] half;
        reg [15:0] quarter;
        reg [7:0] octet;
        reg [3:0] nibble;
        reg [1:0] pair;
        begin
            first_slot[5] = !(|mask[31:0]);
            half = first_slot[5] ? mask[63:32] : mask[31:0];
            first_slot[4] = !(|half[15:0]);
            quarter = first_slot[4] ? half[31:16] : half[15:0];
            first_slot[3] = !(|quarter[7:0]);
            octet = first_slot[3] ? quarter[15:8] : quarter[7:0];
            first_slot[2] = !(|octet[3:0]);
            nibble = first_slot[2] ? octet[7:4] : octet[3:0];
            first_slot[1] = !(|nibble[1:0]);
            pair = first_slot[1] ? nibble[3:2] : nibble[1:0];
            first_slot[0] = !pair[0];
        end
    endfunction

    function automatic [2:0] first_word(input [7:0] mask);
        reg [3:0] nibble;
        reg [1:0] pair;
        begin
            first_word[2] = !(|mask[3:0]);
            nibble = first_word[2] ? mask[7:4] : mask[3:0];
            first_word[1] = !(|nibble[1:0]);
            pair = first_word[1] ? nibble[3:2] : nibble[1:0];
            first_word[0] = !pair[0];
        end
    endfunction

    function automatic [7:0] nonempty_words(input [FRAMES-1:0] mask);
        integer w;
        begin
            for (w = 0; w < 8; w = w+1) nonempty_words[w] = |mask[w*64 +: 64];
        end
    endfunction

    function automatic [9:0] first_page(input [FRAMES-1:0] mask);
        reg [7:0] words;
        reg [2:0] word_index;
        begin
            words = nonempty_words(mask);
            word_index = first_word(words);
            first_page = |words ? {1'b0, word_index, first_slot(mask[{word_index,6'b0} +: 64])} : 10'd512;
        end
    endfunction

    function automatic [FRAMES-1:0] page_range(input [9:0] first, input [9:0] last);
        begin
            page_range = ({FRAMES{1'b1}} << first) & ~({FRAMES{1'b1}} << last);
        end
    endfunction

    function automatic [63:0] handle(input [5:0] id, input [35:0] version);
        handle = {1'b1, version, id, 21'b0};
    endfunction

    function automatic valid_handle(input [63:0] address);
        valid_handle = address[63] && active[address[26:21]] &&
                       generation[address[26:21]] == address[62:27];
    endfunction

    wire [5:0] extension_slot = descriptor_extend[26:21];
    wire [5:0] descriptor_slot = descriptor_extend == 0 ? first_slot(~trial_slots) : extension_slot;
    wire [9:0] descriptor_pages = 10'((descriptor_bytes + 22'd4095) >> 12);
    wire protect_margin = protected_entries != 0 && reserve_mode != CLAIM && !reserve_first_dma;
    wire [8:0] required_entries = 9'(used_entries) + 9'(reserve_new_count) + 9'(progress_count)
        + (reserve_mode == CLAIM ? 9'd0 : 9'(protected_entries))
        + (protect_margin && directory_headroom == 0 ? 9'd1 : 9'(directory_headroom));
    wire [9:0] page_margin = mandatory_margin && page_reserve == 0 ? 10'd1 : page_reserve;
    wire [FRAMES-1:0] allocation_mask = borrowing ? trial | ~protected_frames :
                                       mode == CLAIM ? trial : trial | protected_frames;
    wire [9:0] run_start = first_page(~allocation_mask & ({FRAMES{1'b1}} << scan_cursor));
    wire [9:0] run_end = first_page(allocation_mask & ({FRAMES{1'b1}} << run_start));
    wire [9:0] scan_length = run_end - run_start;
    wire [3:0] tail_index = 4'(existing_runs - 1'b1);
    wire [9:0] tail_next = {1'b0, run_first[slot][tail_index*9 +: 9]} +
                            {1'b0, run_pages_minus_one[slot][tail_index*9 +: 9]} + 10'd1;
    wire adjacent = extending && ({1'b0, tail_next} + {1'b0, allocation_pages} <= 11'd512) &&
                    !(|(allocation_mask & page_range(tail_next, tail_next + allocation_pages)));
    wire [9:0] take_pages = best_pages[SEGMENT_INDEX'(picked)] < remaining ? best_pages[SEGMENT_INDEX'(picked)] : remaining;
    wire [5:0] close_slot = close_handle[26:21];
    wire [5:0] unpin_slot = unpin_handle[26:21];
    wire [5:0] pin_slot = pin_handle[26:21];
    wire good_close = valid_handle(close_handle) && !closing[close_slot] && close_handle[20:0] == 0;
    wire good_unpin = valid_handle(unpin_handle) && pins[unpin_slot] != 0;
    wire [22:0] pin_end = {2'b0, pin_handle[20:0]} + {1'b0, pin_bytes};
    // A committed extension hides its added logical range until publication.
    reg [20:0] visible_end [0:SLOTS-1];
    wire [20:0] pin_visible_end = committed_slots[pin_slot] ? visible_end[pin_slot] : end_byte[pin_slot];
    wire good_pin = valid_handle(pin_handle) && !closing[pin_slot] && pin_bytes != 0 &&
                    pin_end <= {2'b0, pin_visible_end} + 23'd1;

    reg [SLOTS-1:0] reclaimable;
    integer s;
    always @* begin
        for (s = 0; s < SLOTS; s = s+1)
            reclaimable[s] = closing[s] && pins[s] == 0;
    end
    wire [5:0] retire_slot = first_slot(reclaimable);
    wire [3:0] retire_index = run_count[retire_slot] - 1'b1;
    wire [8:0] retire_pages = run_pages_minus_one[retire_slot][retire_index*9 +: 9];
    wire [8:0] retire_frame = run_first[retire_slot][retire_index*9 +: 9] + retire_pages;
    wire retire = state == IDLE && |reclaimable;
    assign reserve_ready = state == IDLE && (!grant_valid || grant_ready) && !retire;
    assign descriptor_ready = state == DESCRIPTOR;
    assign close_ready = 1'b1;
    // Report allocatable capacity. A closing object's directory entry belongs
    // to that object until its last physical page has retired.
    assign borrowable_pages = protected_page_count - borrowed_pages;
    assign available_pages = 10'd512 - used_frames - borrowable_pages;
    assign available_entries = 7'd64 - used_entries - {1'b0, protected_entries};
    assign progress_pending = protected_entries != 0;
    assign empty = used_frames == 0 && protected_entries == 0;

    reg translating;
    reg [SEGMENTS*9-1:0] translating_first, translating_pages_minus_one;
    reg [42:0] translating_tag;
    reg [21:0] pending_bytes;
    reg [20:0] logical_offset;
    reg [21:0] segment_logical;
    reg [3:0] segment_index;
    reg [42:0] cache_tag [0:3];
    reg [21:0] cache_logical [0:3], cache_length [0:3];
    reg [20:0] cache_physical [0:3];
    reg [1:0] replace_cache;
    reg hit;
    reg [1:0] hit_index;
    integer e;
    always @* begin
        hit = 0;
        hit_index = 0;
        for (e = 3; e >= 0; e = e-1)
            if (cache_tag[e] == translating_tag && {1'b0, logical_offset} >= cache_logical[e] &&
                {1'b0, logical_offset} - cache_logical[e] < cache_length[e]) begin
                hit = 1;
                hit_index = 2'(e);
            end
    end
    wire [21:0] segment_length =
        ({13'b0, translating_pages_minus_one[segment_index*9 +: 9]} + 22'd1) << 12;
    wire [21:0] span_logical = hit ? cache_logical[hit_index] : segment_logical;
    wire [21:0] span_length = hit ? cache_length[hit_index] : segment_length;
    wire [20:0] span_physical = hit ? cache_physical[hit_index] :
                              {translating_first[segment_index*9 +: 9], 12'b0};
    wire [21:0] span_skip = {1'b0, logical_offset} - span_logical;
    wire [21:0] span_left = span_length - span_skip;
    wire [21:0] take_bytes = pending_bytes < span_left ? pending_bytes : span_left;
    assign pin_ready = !translating && (!translation_valid || translation_ready) && total_pins < 7'(PIN_LIMIT) &&
                       !(close_valid && close_ready && close_slot == pin_slot);
    wire start_pin = pin_valid && pin_ready && good_pin;
    wire end_pin = unpin_valid && good_unpin;

    integer i;
    integer pos;
    reg [BATCH_INDEX-1:0] tx;
    always @* tx = BATCH_INDEX'(index);
    always @(posedge clk) begin
        if (!rst_n) begin
            state <= IDLE;
            busy <= 0;
            protected_frames <= 0;
            protected_entries <= 0;
            protected_page_count <= 0;
            borrowed_pages <= 0;
            active <= 0;
            closing <= 0;
            used_frames <= 0;
            used_entries <= 0;
            grant_valid <= 0;
            grant_handles <= 0;
            grant_status <= GRANTED;
            free_valid <= 0;
            free_frame <= 0;
            free_directory <= 0;
            close_error <= 0;
            unpin_error <= 0;
            translating <= 0;
            total_pins <= 0;
            committed_slots <= 0;
            translating_tag <= 0;
            translation_valid <= 0;
            translation_error <= 0;
            translation_count <= 0;
            translation_addresses <= 0;
            translation_bytes <= 0;
            replace_cache <= 0;
            for (i = 0; i < SLOTS; i = i+1) begin
                pins[i] <= 0;
                generation[i] <= 0;
                run_count[i] <= 0;
            end
            for (i = 0; i < 4; i = i+1) begin
                cache_tag[i] <= 0;
                cache_logical[i] <= 0;
                cache_length[i] <= 0;
            end
        end else begin
            free_valid <= retire;
            free_directory <= retire && retire_pages == 0 && retire_index == 0;
            if (grant_ready) grant_valid <= 0;
            if (translation_ready) translation_valid <= 0;

            if (retire) begin
                free_frame <= retire_frame;
                busy[retire_frame] <= 0;
                used_frames <= used_frames - 1'b1;
                if (protected_frames[retire_frame]) borrowed_pages <= borrowed_pages - 1'b1;
                if (retire_pages != 0) begin
                    run_pages_minus_one[retire_slot][retire_index*9 +: 9] <= retire_pages - 1'b1;
                end else begin
                    run_count[retire_slot] <= retire_index;
                    if (retire_index == 0) begin
                        active[retire_slot] <= 0;
                        closing[retire_slot] <= 0;
                        used_entries <= used_entries - 1'b1;
                    end
                end
            end

            close_error <= close_valid && close_ready && !good_close;
            unpin_error <= unpin_valid && !good_unpin;
            if (close_valid && close_ready && good_close) closing[close_slot] <= 1;
            if (start_pin && (!end_pin || pin_slot != unpin_slot))
                pins[pin_slot] <= pins[pin_slot] + 1'b1;
            if (end_pin && (!start_pin || pin_slot != unpin_slot))
                pins[unpin_slot] <= pins[unpin_slot] - 1'b1;
            if (start_pin != end_pin)
                total_pins <= start_pin ? total_pins + 1'b1 : total_pins - 1'b1;

            if (pin_valid && pin_ready) begin
                translation_count <= 0;
                translation_error <= !good_pin;
                if (!good_pin) begin
                    translation_valid <= 1;
                end else begin
                    translating <= 1;
                    translating_first <= run_first[pin_slot];
                    translating_pages_minus_one <= run_pages_minus_one[pin_slot];
                    translating_tag <= pin_handle[63:21];
                    logical_offset <= pin_handle[20:0];
                    pending_bytes <= pin_bytes;
                    segment_logical <= 0;
                    segment_index <= 0;
                end
            end
            if (translating) begin
                if (hit || span_skip < span_length) begin
                    translation_addresses[translation_count*21 +: 21] <= span_physical + span_skip[20:0];
                    translation_bytes[translation_count*22 +: 22] <= take_bytes;
                    translation_count <= translation_count + 1'b1;
                    if (!hit) begin
                        cache_tag[replace_cache] <= translating_tag;
                        cache_logical[replace_cache] <= segment_logical;
                        cache_length[replace_cache] <= segment_length;
                        cache_physical[replace_cache] <= span_physical;
                        replace_cache <= replace_cache + 1'b1;
                    end
                    logical_offset <= logical_offset + take_bytes[20:0];
                    pending_bytes <= pending_bytes - take_bytes;
                    segment_logical <= 0;
                    segment_index <= 0;
                    if (take_bytes == pending_bytes) begin
                        translating <= 0;
                        translation_valid <= 1;
                    end
                end else begin
                    segment_logical <= segment_logical + segment_length;
                    segment_index <= segment_index + 1'b1;
                end
            end

            case (state)
            IDLE: if (reserve_valid && reserve_ready) begin
                req_count <= reserve_count;
                expected_new_entries <= reserve_new_count;
                trial_count <= reserve_count + progress_count;
                mode <= reserve_mode;
                page_reserve <= page_headroom;
                mandatory_margin <= protect_margin;
                trial <= reserve_mode == CLAIM ? ~protected_frames : busy;
                trial_frames <= reserve_mode == CLAIM ? 10'd512 - protected_page_count :
                                                       used_frames;
                trial_borrowed_pages <= borrowed_pages;
                trial_slots <= active;
                extended_slots <= 0;
                new_slots <= 0;
                new_entries <= 0;
                index <= 0;
                grant_handles <= 0;
                if (reserve_count == 0 || 6'(reserve_count) + 6'(progress_count) > 6'(BATCH) ||
                    reserve_new_count > reserve_count || reserve_mode == 3 ||
                    (reserve_mode == PROTECT && (protected_entries != 0 || progress_count == 0)) ||
                    (reserve_mode == CLAIM && (progress_count != 0 || protected_entries == 0 ||
                                               6'(reserve_count) != protected_entries))) begin
                    grant_status <= INVALID;
                    grant_valid <= 1;
                end else if (reserve_mode == CLAIM && borrowed_pages != 0) begin
                    grant_status <= PAGES;
                    grant_valid <= 1;
                end else if (required_entries > 9'd64) begin
                    grant_status <= DIRECTORY;
                    grant_valid <= 1;
                end else state <= DESCRIPTOR;
            end
            DESCRIPTOR: if (descriptor_valid) begin
                if (descriptor_bytes == 0 || descriptor_bytes > 22'd2097152 || descriptor_segments == 0 ||
                    (descriptor_borrow && (mode != CHECK || index >= req_count ||
                     descriptor_extend != 0 || protected_entries == 0)) ||
                    (index < req_count && descriptor_extend == 0 && (&generation[descriptor_slot])) ||
                    (descriptor_extend != 0 && (index >= req_count || mode != CHECK ||
                     descriptor_use != OUTPUT_OBJECT || object_use[extension_slot] != OUTPUT_OBJECT ||
                     !valid_handle(descriptor_extend) || closing[extension_slot] ||
                     extended_slots[extension_slot] || descriptor_extend[20:0] != 0 ||
                     end_byte[extension_slot][11:0] != 12'hfff || descriptor_bytes[11:0] != 0 ||
                     ({2'b0, end_byte[extension_slot]} + {1'b0, descriptor_bytes} >= 23'd2097152)))) begin
                    state <= IDLE;
                    grant_status <= INVALID;
                    grant_valid <= 1;
                end else if (descriptor_extend == 0 && &trial_slots) begin
                    state <= IDLE;
                    grant_status <= DIRECTORY;
                    grant_valid <= 1;
                end else if ((descriptor_borrow && descriptor_pages > protected_page_count - trial_borrowed_pages) ||
                             {1'b0, trial_frames} + (descriptor_borrow ? 11'd0 : {1'b0, descriptor_pages}) +
                             (mode == CLAIM ? 11'd0 : {1'b0, page_margin} +
                              {1'b0, protected_page_count} - {1'b0, trial_borrowed_pages}) > 11'd512) begin
                    state <= IDLE;
                    grant_status <= PAGES;
                    grant_valid <= 1;
                end else begin
                    slot <= descriptor_slot;
                    allocation_pages <= descriptor_pages;
                    remaining <= descriptor_pages;
                    object_bytes <= descriptor_bytes;
                    usage <= descriptor_use;
                    borrowing <= descriptor_borrow;
                    extension_offset <= descriptor_extend == 0 ? 22'd0 : {1'b0,end_byte[descriptor_slot]} + 1'b1;
                    extending <= descriptor_extend != 0;
                    existing_runs <= descriptor_extend == 0 ? 4'd0 : run_count[descriptor_slot];
                    segment_limit <= descriptor_extend == 0 ?
                        (descriptor_segments < 4'(SEGMENTS) ? descriptor_segments : 4'(SEGMENTS)) :
                        4'(SEGMENTS) - run_count[descriptor_slot];
                    tx_first[tx] <= descriptor_extend == 0 ? 0 : run_first[descriptor_slot];
                    tx_pages_minus_one[tx] <= descriptor_extend == 0 ? 0 : run_pages_minus_one[descriptor_slot];
                    if (descriptor_extend != 0) extended_slots[descriptor_slot] <= 1;
                    else trial_slots[descriptor_slot] <= 1;
                    picked <= 0;
                    merge_tail <= 0;
                    scan_cursor <= 0;
                    for (i = 0; i < SEGMENTS; i = i+1) begin
                        best_first[i] <= 0;
                        best_pages[i] <= 0;
                    end
                    state <= PREPARE;
                end
            end
            PREPARE: begin
                if (adjacent) begin
                    best_first[0] <= tail_next[8:0];
                    best_pages[0] <= allocation_pages;
                    segment_limit <= 1;
                    merge_tail <= 1;
                    state <= PICK;
                end else if (allocation_pages == 1) begin
                    free_word <= first_word(nonempty_words(~allocation_mask));
                    state <= SINGLE;
                end else state <= SCAN;
            end
            SINGLE: begin
                best_first[0] <= {free_word, first_slot(~allocation_mask[{free_word,6'b0} +: 64])};
                best_pages[0] <= 1;
                state <= PICK;
            end
            SCAN: begin
                if (scan_length >= allocation_pages) begin
                    best_first[0] <= run_start[8:0];
                    best_pages[0] <= scan_length;
                    state <= PICK;
                end else if (run_start == 512) begin
                    state <= PICK;
                end else begin
                    scan_cursor <= run_end;
                    pos = SEGMENTS;
                    for (i = SEGMENTS-1; i >= 0; i = i-1)
                        if (scan_length > best_pages[i]) pos = i;
                    for (i = 0; i < SEGMENTS; i = i+1) begin
                        if (i == pos) begin
                            best_first[i] <= run_start[8:0];
                            best_pages[i] <= scan_length;
                        end else if (i > pos) begin
                            best_first[i] <= best_first[i-1];
                            best_pages[i] <= best_pages[i-1];
                        end
                    end
                end
            end
            PICK: begin
                if (picked == segment_limit || take_pages == 0) begin
                    state <= IDLE;
                    grant_status <= FRAGMENTED;
                    grant_valid <= 1;
                end else begin
                    trial <= trial | page_range({1'b0,best_first[SEGMENT_INDEX'(picked)]},
                                               {1'b0,best_first[SEGMENT_INDEX'(picked)]} + take_pages);
                    if (merge_tail) begin
                        tx_pages_minus_one[tx][tail_index*9 +: 9] <=
                            run_pages_minus_one[slot][tail_index*9 +: 9] + take_pages[8:0];
                    end else begin
                        tx_first[tx][(existing_runs+picked)*9 +: 9] <= best_first[SEGMENT_INDEX'(picked)];
                        tx_pages_minus_one[tx][(existing_runs+picked)*9 +: 9] <= take_pages[8:0] - 1'b1;
                    end
                    picked <= picked + 1'b1;
                    remaining <= remaining - take_pages;
                    if (take_pages == remaining) state <= NEXT;
                end
            end
            NEXT: begin
                tx_slot[tx] <= slot;
                tx_merged[tx] <= merge_tail;
                tx_end[tx] <= 21'(extension_offset + object_bytes - 1'b1);
                tx_use[tx] <= usage;
                tx_count[tx] <= existing_runs + (merge_tail ? 4'd0 : picked);
                tx_handle[tx] <= handle(slot, generation[slot] + (extending ? 36'd0 : 36'd1))
                                 | {42'b0, extension_offset};
                if (index < req_count && !extending) begin
                    new_entries <= new_entries + 1'b1;
                    new_slots[slot] <= 1;
                end
                if (borrowing) trial_borrowed_pages <= trial_borrowed_pages + allocation_pages;
                trial_frames <= trial_frames + allocation_pages;
                if (index+1'b1 == req_count) begin
                    candidate <= trial;
                    candidate_frames <= trial_frames + allocation_pages;
                end
                if (index+1'b1 == req_count &&
                    new_entries + (extending ? 7'd0 : 7'd1) != 7'(expected_new_entries)) begin
                    state <= IDLE;
                    grant_status <= INVALID;
                    grant_valid <= 1;
                end else if (index+1'b1 == trial_count) begin
                    commit_index <= 0;
                    state <= COMMIT;
                end else begin
                    index <= index + 1'b1;
                    state <= DESCRIPTOR;
                end
            end
            COMMIT: begin
                // Requests can overlap table writes to other objects. New handles are
                // published in the grant. An old handle retains its pre-extension limit.
                committed_slots[tx_slot[BATCH_INDEX'(commit_index)]] <=
                    extended_slots[tx_slot[BATCH_INDEX'(commit_index)]];
                visible_end[tx_slot[BATCH_INDEX'(commit_index)]] <=
                    end_byte[tx_slot[BATCH_INDEX'(commit_index)]];
                generation[tx_slot[BATCH_INDEX'(commit_index)]] <= tx_handle[BATCH_INDEX'(commit_index)][62:27];
                end_byte[tx_slot[BATCH_INDEX'(commit_index)]] <= tx_end[BATCH_INDEX'(commit_index)];
                object_use[tx_slot[BATCH_INDEX'(commit_index)]] <= tx_use[BATCH_INDEX'(commit_index)];
                run_count[tx_slot[BATCH_INDEX'(commit_index)]] <= tx_count[BATCH_INDEX'(commit_index)];
                run_first[tx_slot[BATCH_INDEX'(commit_index)]] <= tx_first[BATCH_INDEX'(commit_index)];
                run_pages_minus_one[tx_slot[BATCH_INDEX'(commit_index)]] <= tx_pages_minus_one[BATCH_INDEX'(commit_index)];
                grant_handles[commit_index*64 +: 64] <= tx_handle[BATCH_INDEX'(commit_index)];
                for (i = 0; i < 4; i = i+1)
                    if (tx_merged[BATCH_INDEX'(commit_index)] &&
                        cache_tag[i] == tx_handle[BATCH_INDEX'(commit_index)][63:21]) cache_tag[i] <= 0;
                commit_index <= commit_index + 1'b1;
                if (commit_index+1'b1 == req_count) state <= PUBLISH;
            end
            PUBLISH: begin
                active <= active | new_slots;
                committed_slots <= 0;
                used_entries <= used_entries + new_entries;
                if (mode == CLAIM) begin
                    busy <= busy | (trial & protected_frames);
                    used_frames <= used_frames + trial_frames - (10'd512 - protected_page_count);
                    protected_frames <= 0;
                    protected_entries <= 0;
                    protected_page_count <= 0;
                end else begin
                    busy <= candidate;
                    used_frames <= candidate_frames;
                    borrowed_pages <= trial_borrowed_pages;
                    if (mode == PROTECT) begin
                        protected_frames <= trial & ~candidate;
                        protected_entries <= 6'(trial_count - req_count);
                        protected_page_count <= trial_frames - candidate_frames;
                    end
                end
                grant_status <= GRANTED;
                grant_valid <= 1;
                state <= IDLE;
            end
            default: state <= IDLE;
            endcase
        end
    end
endmodule
