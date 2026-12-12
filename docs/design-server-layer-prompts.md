# Long prompts layer by layer in the server (design)

Status: 2026-12-12, a proposal; no code yet. `runz` runs a long prompt of a model with streamed experts layer by layer;
`serverz` runs it chunk by chunk and re-reads experts for every chunk. On two owners' B580s (#123, one card each, Qwen4
35B-A3B, a 22,777-token prompt, chunks of 2,048) that costs the server this much:

| Owner, mode | Chunk by chunk | Layer by layer | Experts taken from the RAM tier |
|---|---|---|---|
| Andr010-lang, precise | 256 / 397 tok/s | 453 / 448 | 77,083 -> 15,564 |
| Andr010-lang, fast | 463 / 464 | 540 / 536 | 72,563 -> 14,615 |
| cbetti (12 GiB of RAM, experts over NFS), precise | 43.1 / 43.1 | 83.8 / 82.9 | 35,078 -> 6,989 |
| cbetti, fast | 47.7 / 45.7 | 89.8 / 88.3 | 35,420 -> 6,940 |

## Proposal

1. One engine function, `prompt_piece()`, says how many tokens a `forward` call should take: the segment (`lm_seg_`)
   where layer by layer is wanted, else one chunk. `feed_tokens` (`tools/server_chat.h`) asks it before every piece.
2. On by default only where measured faster: a model with streamed experts whose cache does not hold them all. A
   switch turns it on or off everywhere, so owners can measure the rest.
3. One chunk at a time as before while another conversation is running, on a layer split, and for Inkling 2 and
   DeepSeek-V4.1.
4. No extra GPU memory: the server already allocates the segment's buffer and never uses it. Where the server stays
   chunk by chunk, the buffer is no longer made, and its 0.14-0.59 GiB go to the expert cache or the context.

## 1. What each program does today

- **`Engine::forward`** goes layer by layer (`forward_layer_major`) when a call is longer than a chunk and
  `lm_prompts()` holds: just-in-time weights, streamed experts, or a dense tensor split with `ARC_TP_OVERLAP`. It cuts
  the call into segments of `lm_seg_` tokens; each layer runs all of a segment's chunks before the next layer starts.
- **`runz`** gives the whole prompt in one call, so it goes layer by layer. `--feed-step N` gives N tokens a call:
  with N = the chunk, chunk by chunk. `--feed-step 0` is the default, one call.
- **`serverz`** gives the whole piece in one call only when `w8_resident` is false. A model with streamed experts has it
  true (its other weights are on the GPU), so `feed_tokens` gives one chunk a call and the condition "longer than a
  chunk" never holds.
- **Why:** the loop's reasons are between chunks: a cancel, the progress line, another conversation's turn, a
  checkpoint. The just-in-time case got its own branch because it decoded every matrix again for each chunk. Streamed
  experts have the same problem, but the test is on `w8_resident` alone.
- So `runz`'s numbers for MoE prompts longer than a chunk (`--bench-pp 16384` and up) are layer by layer, and the
  server's are not.

## 2. When it is used

| Case | Measured | Proposal |
|---|---|---|
| Experts partly in RAM or on the SSD, B580 | +14 to +94 % (above) | on |
| The same on the laptop (125H), Qwen4 fast, 88 % cached, 25,357 tokens, chunk 4,096 | 386 / 394 -> 388 / 383 tok/s: no difference | on, with the rule above |
| The same, precise, 81 % cached, 16,384 tokens (2026-12-11) | 180.4 -> 183.5 tok/s, within the drift | on |
| All experts cached, the laptop, 35B, 25,357 tokens, chunk 4,096 | 605 / 596 -> 628 / 626 tok/s: +4.4 % | off until a B60 or B70 measures it |
| All experts cached, B60 / B70 | not measured | off |

- The laptop runs are A B B A after a warm run, with the same logits in every run (35B 00F5D9EFD357BA4B, Qwen4 fast
  9D8610F8BC269038).
- With every expert cached, no expert read is saved; what remains is that each matrix is decoded once a segment instead
  of once a chunk. That card would pay the wider checkpoints of section 5 for a small gain, hence the measurement first.
- "All cached" is the cache's own state after the load, not an estimate from sizes. On a tensor split every shard must
  hold all of its part for the split to count as cached.

## 3. The segment and its memory

`lm_seg_`: 8,192 tokens for Qwen4 and Flash Next (4 residual streams a row), 16,384 for the 35B, never more than the
context, rounded down to whole chunks. The buffer holds one more chunk.

| Model | Chunk 4,096 | Chunk 2,048 | Holds |
|---|---|---|---|
| Qwen4 35B-A3B | 0.47 GiB | 0.39 GiB | 4 streams x 2,048 floats and the n-gram rows |
| Flash Next | 0.59 GiB | 0.49 GiB | 4 streams x 2,560 floats and the n-gram rows |
| Qwen3.6 35B-A3B | 0.16 GiB | 0.14 GiB | 2,048 floats |
| Inkling 2 Mini | none | none | never takes this path |

- Seen in a buffer dump at chunk 4,096 (`ARC_DUMP_BUFS`): Qwen4 384 + 96 MB, the 35B 160 MB. Flash Next and the
  2,048 column are computed.
- **It is in the memory plan already:** `alloc_buffers` makes it whenever experts are streamed, in the dry run that
  chooses `--ctx auto` too, and the expert cache takes what is left after it. The change allocates nothing on the GPU.
- **Wasted until now, in every release:** the server has made this buffer for models with streamed experts, and fed them
  chunk by chunk, since the first published version (2026.11.06 and the builds before it). Flash Next and the 35B since
  then, Qwen4 since it was added. Inkling 2's was found and removed on 2026-12-02. `runz` does use it.
- **Given back where it is not used:** the server tells the engine at load that its calls are never longer than a chunk,
  and `lm_stream_alloc()` then makes no buffer. That covers the switch off, a layer split, and a card that holds every
  expert. For the last one the load decides in this order: if all experts fit without the buffer, no buffer and chunk
  by chunk; else the buffer, the cache from what is left, and layer by layer.
- What it is worth: Qwen4's 0.39-0.47 GiB are 2-3 % of its 16.8 GiB of experts (UD-IQ4_XS). On a card that streams, the
  buffer is worth far more as a segment (section 2) than as cache. On a card that holds them all, it becomes context.
- Step 0, on its own and before the rest: today's chunk-by-chunk server without the buffer. Same output, more room. It
  is superseded on cards that stream, so it only makes sense if the rest is postponed.
- Longer segments would read even fewer experts but take room from the cache. Not part of this change.

## 4. Cancel, progress and keep-alives

- **A cancel is answered sooner than today.** Chunk by chunk, with resident weights, the client is checked between
  chunks only. Layer by layer it is checked after every layer of the segment. Worked out from the speeds above, a
  segment spread evenly over 40 layers:

  | B580 | Today: one chunk of 2,048 | A layer of a segment of 8,192 | A whole segment |
  |---|---|---|---|
  | Andr010-lang, precise | 5-8 s | ~0.5 s | ~18 s |
  | Andr010-lang, fast | 4.4 s | ~0.4 s | ~15 s |
  | cbetti, precise | ~48 s | ~2.5 s | ~99 s |
  | cbetti, fast | 43-45 s | ~2.3 s | ~92 s |

  The first layers can take longer than the average while their experts are read, and the last layer, the MTP block and
  the head run without a check. To be measured.
- **A cancel loses more work:** the whole segment instead of nothing (section 5).
- **Progress:** `forward_layer_major` reports after every layer, the count growing by 1/40 of the segment, and
  `report_in` limits the lines to ~7 a second. These lines also keep the connection alive: the longest silence becomes a
  layer instead of a chunk.

## 5. Prefix reuse and checkpoints

- **Where a state exists.** Inside a segment no position has the state of every layer at once. At its end all layers are
  at the same position, and everything the server keeps there today can be kept.
- **The stages do not move:** the system prompt's end, the turn starts and the prompt's end are still the ends of calls,
  so their snapshots and the saved prefixes are the same. A stage shorter than a chunk runs as today.
- **Checkpoints (#147) get wider:** today one every 2,048 or 4,096 tokens, which also cuts the calls to one chunk. With
  one a segment, a prompt that changes in the middle recomputes up to 8,192 tokens (Qwen4) or 16,384 (the 35B) before
  its first new token. Fewer of them also use less RAM.
- **After a cancel:** `keep_block` copies the recurrent states to RAM at the segment's start and `cancel_block` puts
  them back. The attention's cached rows past that point are written again by the next request. So a cancelled segment
  leaves the position it started at, with every segment before it kept.
- **Later, if the wider checkpoints hurt: chunk-spaced ones from inside a segment.** A layer's recurrent state after
  chunk c is the one chunk by chunk leaves there, so a checkpoint can be gathered layer by layer. Three parts need care
  in Qwen4 and Flash Next: the block attention's tails lie in another layer's record and must be copied when their own
  layer runs; the last two token ids are written for the whole segment at its start and must come from the prompt; the
  MTP block's row comes after all layers. A step of its own, only after the first one is measured.

## 6. Several conversations (`--slots`)

- `take_turns` runs between calls, so a running answer would stand still for a whole segment: 15-18 s on the faster
  B580, over 90 s on the slower, against 4-8 s and ~48 s today.
- So the piece is chosen before every call: **one chunk while any other slot is busy, a segment otherwise.** Both start
  at chunk boundaries, so switching between them does not change the output.
- What remains: a request that arrives during a segment waits for its end. Stopping the segment for it would throw the
  work away. With `--slots 1` nothing changes, as a second request waits for the whole first one anyway.
- Just-in-time weights with several slots take pieces of 8,192 today whether another slot runs or not. The same function
  would serve them; their rule stays as it is.

## 7. Splits, images, MTP, the RAM tier

- **Tensor split:** works with the code there is. Each shard runs the same call, and `tp_cancelled` meets at a barrier
  after each layer. Its speed is not measured.
- **Layer split: not in the first version.** The stages run one after the other inside a call, and a cancel works only
  between calls, so it would wait for a segment through every GPU. The rows handed over would also grow in RAM from a
  chunk's to a segment's (Qwen4: 64 -> 256 MB a stage at chunk 2,048).
- **Images** that run inline with the text (Qwen4 and the 35B without `--mtp`) work: the segment writes its rotary
  positions once, at most 192 KB. With `--mtp` an image goes through its own call as today, and only the text between
  images can use segments.
- **`--mtp`:** the MTP block runs over the segment's chunks after the last layer, as in `runz`. Its experts are read
  once for the segment too.
- **The RAM tier and the cache's order** need no change: since 2026-12-11 a segment's experts stay at the back of the
  cache's list until it ends (`SegmentOrder`), and the read-ahead counts the segment's tokens.
- **DeepSeek-V4.1** stays chunk by chunk: a cancel resets its whole conversation, and `ARC_DS_LM` is opt-in. **Inkling
  2** has a graph of its own that runs a chunk at a time.

## 8. Tests before it merges

1. **Bit for bit.** Chunks start at the same positions with the same sizes, so the logits must be equal, no KL needed.
   `runz` one call against `--feed-step <chunk>`: the 35B and Qwen4 in both modes, on two prompt lengths, with `--mtp`
   on both fixed prompts, accepted drafts reported. On B-series cards with `ARC_XCPU=0`.
2. **The server against itself,** the switch off and on, greedy: the same text and log-probs for a new long prompt, a
   second turn, a prompt that changes in the middle (a checkpoint restored), and an inline image.
3. **Cancel** during the first, a middle and the last segment, then the same request again: the same text as without a
   cancel. The time to the answer is logged.
4. **Two slots,** one answering while a long prompt arrives, and the other way round: both texts equal their single
   runs, and the longest pause of the answer is reported.
5. **A simulated tensor split** (`ARC_TP_SIM=1 --gpus 2`) with 1 and 3. A layer split: still chunk by chunk.
6. **Memory:** the same buffer dump before and after where segments are used; without the buffer, and with the larger
   cache or context, where they are not.
7. **Owners:** the 22,777-token prompt through the server on a B580, off and on. On a B60 or B70 with every expert
   cached, `runz` in both orders, which decides the second half of section 2.

## Open for review

- Wider checkpoints on cards that stream their experts: this design accepts them in the first version.
- The switch's name; `ARC_PROMPT_LAYERS=0/1` is proposed.
