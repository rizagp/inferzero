# DeepSeek-V4.1's attention and mixes on the shared kernels

The plan of the move (2026-12-26). The model itself: [deepseek41-spec.md](deepseek41-spec.md); the shared layer:
[design-shared-gemm.md](design-shared-gemm.md). DeepSeek's products already go through `linear` and its experts through
the shared expert path. What this moves: its attention over the window and the selected compressed rows, the window
ring, and the reads and writes of its 4 residual streams.

## Launches today

Counted from `zero/engine_ds41.h` (`ds_layer`), without the MoE part (`layer_moe`, the shared path):

| Step | Kernels | One token | A chunk (16-head form) |
|---|---|---|---|
| attention site's mixes | `ds_mix_part`, `ds_mix_fin` | 2 | 2 |
| its input: read, norm, int8 | `ds_collapse` | 1 | 1 |
| q_a, kv | `linear` | 2 | 2 |
| q_a's norm, q_b | `rmsnorm_quant`, `linear` | 2 | 2 |
| RoPE of the key row and of the queries | `ds_norm_rope` | 2 | 2 |
| attention | `ds_attn_split` + `ds_attn_comb`; `ds_attn_gh` | 2 | 1 |
| the window ring | `ds_ring_store` | 1 | 1 |
| 8 output groups | 8 x (`quant` + `linear`) | 16 | 16 |
| out_b | `quant`, `linear` | 2 | 2 |
| streams written | `ds_expand` | 1 | 1 |
| FFN site: mixes, input, streams written | `ds_mix_*`, `ds_collapse`, `ds_expand` | 4 | 4 |
| **A plain layer** | | **35** | **34** |

On top: an index layer 5 (`ix_proj`, `ix_q_b`, the queries' RoPE, scores, top-k), the candidate layer 4 more, a KV source
1-2 products and 5 launches when a group of rows is complete (else 1, `ds_pend_store`), an Engram layer 3.

**The floor** (design-shared-gemm.md 3.7) is 10 launches a plain layer with the MoE's 3, so 7 for this part: the mix
product, q_a + kv, q_b, the attention, the output groups, out_b, the FFN's mix product.

**After step 4** (bit for bit): 24 launches with one token, 26 for a chunk.

| Fold | One token | A chunk |
|---|---|---|
| the key rows' and the queries' RoPE in one launch (`ds_rope_qk`) | -1 | -1 |
| one token's key straight into its window slot: the key it replaces is W positions back, out of the window | -1 | |
| the mixes of up to 8 rows made in `stream_write` (a site's input reads the other site's mix, so its own is first read there) | -2 | |
| the 8 output groups' int8 rows in one launch (`quant_groups`) | -7 | -7 |

Still above the floor: the 8 output products (one launch for them needs a grouped product in the shared layer), the
two launches of the split attention, and the norms and int8 rows between products (they would be epilogues).

## Which shared piece takes what

| Kernel | Goes to | What the shared piece lacked |
|---|---|---|
| `ds_attn_gh` | `attn_fa_gh -DFA_SETS` | a row's keys as a list of two sets (below), a sink, the output's RoPE and grouped rows |
| `ds_attn_split`, `ds_attn_comb` | `attn_fa_g -DFA_SPLIT -DFA_SETS`, `attn_fa_gc` | the same; not bit for bit (below) |
| `ds_attn` | the two above | the form of head counts that 16 does not divide (test models) and of `ARC_DS_ATTN1` |
| `ds_ring_store` | `fa_ring_store`; one token's key goes straight to its slot | a ring of exactly the window |
| `ds_collapse` | `stream_read -DSTREAM_W=4` | weights per token, any number of streams |
| `ds_expand` | `stream_write -DSTREAM_W=4` | the same |
| `ds_mix_part` in chunks | `linear_f32` (XMX where the kind has it) | nothing; the sum of squares needs a pass of its own |
| `ds_mix_fin` | `stream_mix_row`, also inside `stream_write` | the Sinkhorn steps |
| `ds_mix` | nothing: the older form of the two (`ARC_DS_MIX1`) | |

**The two key sets.** A query at position p reads the last W keys, then up to top-k compressed rows that the indexer
chose for it. The recent keys are in two places: this pass's own rows, and before them a ring of W rows (slot p % W). The
ring cannot be written before the attention of a pass of several rows: its first row still needs the keys that the
later rows overwrite. The shared rings (`zero/engine_rings.h`) avoid that with window + chunk rows, which would cost
this model 1,024 more rows a layer, ~42 MB, so the ring stays W rows. `-DFA_SETS` gives each row a list: the recent keys
in order, then the selected rows; blocks of 16 are counted from the list's start.

**The Qwen4 mixers (`hc_*`) do other arithmetic,** so none of them takes DeepSeek's mixes: they norm each stream, gate each
of the E values with a low-rank product and add the output to each stream with one weight. DeepSeek has 24 numbers a
token (4 read, 4 write, a 4 x 4 matrix) from one full product over all streams. That is the form of NemoChonk's
`stream_read` / `stream_write`, with weights per token in place of constants.

**What stays DeepSeek's own:** the compressor (`ds_compress`, `ds_pend_store`), the indexer (`ds_ix_scores16`,
`ds_ix_scores`, `ds_block_max`, `ds_topk`, `ds_cand_map`), `ds_engram`, and `ds_norm_rope`: it rotates the last 64 of 512
values as adjacent pairs, where `attn_prep_g` rotates the whole head as two halves.

**Not bit for bit: the 1-8 row form.** `ds_attn_split` gives a lane 32 of the head's values: a score is 16 partial sums
added by a sub-group reduction, and the running maximum moves with every key. The shared split form gives a lane one
key: a score is one chain of 512 fused steps, and the maximum moves every 16 keys. Both are exact to f32 rounding,
but not equal. So it is a new form behind a switch, checked by KL.

## Order

1. This plan.
2. Bit for bit: the prompt chunks' attention, the ring, the streams' reads and writes.
3. New forms, off until measured: 1-8 rows on the shared split form, int8 key rows, the chunk's mix product on the f32
   strategy.
4. Fewer launches, bit for bit.
5. The replaced kernels deleted, after the GPU runs: `ds_attn_gh`, `ds_ring_store`, `ds_collapse`, `ds_expand`,
   `ds_mix`. `ds_attn_split`, `ds_attn_comb` and `ds_attn` stay until `ARC_FA_SETS=2` has its KL.

What was checked without a GPU: the old and the new kernels of steps 2 and 4 in an emulation of their work-groups and
sub-groups on the CPU, equal bit for bit; step 3's attention forms there within 5e-7 of f64. The compiler may fuse a
multiply and an add differently in two kernels, so only a GPU run shows the same logits.

## The three modes (a proposal, nothing chosen yet)

The model has one form for every mode (`ModeKind::Other`). Its caches are f16 already (`ARC_DS_KV32=1`: f32). Proposed
rows for `zero/gemm/modes.h`, once their KL is measured on the real model:

| Mode | Key rows | Products |
|---|---|---|
| 1 precise | f16 (`KvForm::F16`) | two int8 passes |
| 2 balanced | int8, a scale per 128 values (`ARC_DS_KV8=1`) if it holds 0.015, else f16 | one int8 pass |
| 0 fast | int8 | one int8 pass |

Two passes do not run on this model yet: `ds_layer`'s quantization launches would have to write the second pass's rows.
