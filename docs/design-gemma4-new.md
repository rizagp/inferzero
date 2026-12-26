# Gemma 4, built again on the shared design

The user, 2026-12-26: Gemma 4 leaves the engine whole, its parts in the shared layers and its old paths, and is built
again from nothing on the shared design's fast path, with the three modes, DPAS / DPASW, the wide H8, and every feature
on every card. The files are Google's QAT ones (Q4_0). This page replaces `docs/gemma4-shared-design.md`.

The old code leaves `main` too, right away (the user, the same day). New Models writes the new code, the Optimizer tunes
it, the Developer runs it on the CPU and the GPUs, the Reviewer reviews.

## The models

| | layers | width | FFN | q heads | kv heads, sliding / global | window | more |
|---|---:|---:|---:|---:|---|---:|---|
| E4B | 42 | 2,560 | 10,240 | 8 | 2 / 2 | 512 | per-layer embeddings; the last 18 layers read another layer's K / V |
| 12B | 48 | 3,840 | 15,360 | 16 | 8 / 1 | 1,024 | |
| 26B-A4B | 30 | 2,816 | 2,112 | 16 | 8 / 2 | 1,024 | 128 experts, 8 a token, 704 wide |
| 31B | 60 | 5,376 | 21,504 | 32 | 16 / 4 | 1,024 | |

Every sixth layer is global with 512-dim heads, the others slide with 256-dim heads. The matrices are Q4_0; the
embedding, which is the output head too, is Q6_K; the 26B's router is F32, and the E4B's `per_layer_model_proj` F16.
(E2B is built as E4B is; no QAT file of it is on the test machine yet.)

## How it is described

As Muse Glimmer: a header that fills `Hparams` (`zero/engine_gemma4.h`), run by `layer_attn`, `layer_ffn` and
`layer_moe`. No branch on the model's name in a shared file: a shared file reads a property.

| What Gemma 4 needs | Today | The property |
|---|---|---|
| head size, kv heads, RoPE base and frequency factors by layer | one of each a model | `gemm::AttnLayer`: `hd`, `nkv`, `rope_base`, `rope_ff` |
| K / V of another layer (E2B, E4B) | Gemma's loader | `AttnLayer::kv_from` |
| V RMS-normed without weights | Gemma's prep | a prep option (`-DV_NORM`) |
| 512-dim heads in the int8 attention and the decode split | 128 and 256 checked | `-DPREP_HD=512`, four scales a row |
| a window and a ring in the XMX prompt attention | `attn_fx` has neither | a window and a ring in `attn_fx`, for Glimmer too |
| an image's rows that see each other | Gemma's `win` / `nlo` / `nhi` | the same arguments in every route |
| GELU in the FFN and the experts | Gemma's branches | `Hparams::ffn_gelu` |
| a norm after attention and FFN, a scale a layer | `post_norms`, `L.out_scale` | as they are |
| embeddings times sqrt(width), the softcap at the head | Gemma's branches; Glimmer's | `Hparams::embd_scale`, `softcap` |
| the experts beside the dense FFN, each with its norm | `gemma_experts` | `Hparams::moe_beside_ffn` |
| per-layer embeddings | Gemma's | the shared f32 strategy, `Hparams::n_ple` |

## The three modes

| | K / V | products | limit |
|---|---|---|---|
| 0 fast | K8V8 | one pass: H8 wide (B-series), its 8-lane tile with DPASW (Alchemist), DP4a elsewhere | KL ~0.05 |
| 2 balanced, the default | K8V8 or K8V8R | the fastest that holds | 0.015, ~97 % the same top token |
| 1 precise | f16; K8V8 or K8V8R where they hold | the fastest that holds | 0.015, 98 % |

Known before the first run, on the old code: one int8 pass gives the 12B 0.064 and H8 0.155; 8-bit K and V in every
layer 0.073 to 0.089; small errors that enter the 12B before layer 18 grow. So fast in its plain form is expected to
fail on the 12B. The repairs are tried one at a time, each with its KL and its cost, the cheapest that holds is taken:
rotation (q, K, V, the token rows), a scale a block, a second or third pass, any of them in some layers or matrices
only, f16 K / V in the layers that need it. Every form measured gets a mode or a row in `docs/design-three-modes.md`.
No fix may cost KV memory.

**The 26B needs a second number.** Its router has near-ties: the 8th and 9th expert of a token can lie 0.001 apart, so
any rounding moves some tokens to another expert, and later layers go apart from there. `ref_forward` with
`REF_ROUTES_IN` takes the engine's choices (`ARC_DUMP_ROUTES`) and gives the KL without that. Both are reported; the
limit is on the plain one.

## The order

Each step ends with its check. DP4a first in each step, then XMX: DP4a runs on every card and is the reference for bits.

1. The old code out: loader, layers, drafter, encoders' Gemma parts, the branches in shared files, switches, tests. A
   Gemma 4 file is refused with one line. Every other model bit for bit as before.
2. `AttnLayer` by layer, with Glimmer unchanged bit for bit; the 12B's layers with f16 K / V: KL.
3. K8V8 and K8V8R at 256 and 512 dims: KL by layer range, on the 12B, 31B, E4B.
4. The dense products (the Optimizer): H8 wide, DPASW.
5. The 26B: experts beside the FFN, the expert cache, the RAM tier, the CPU's experts.
6. E4B / E2B: shared K / V, per-layer embeddings.
7. XMX prompt attention over the rings, 16 and 8 lanes.
8. The modes' rows, from the KLs of 3 to 7.
9. Slots, snapshots, rewinds, saved chats, checkpoints; the assistant drafter, the copy drafter, DFlash2.
10. The layer split and the tensor split, 2, 3 and 4 GPUs, with the drafter.
11. Images and audio on the shared encoder.
12. The server and web UI: chat format, thinking, tool calls, `--ctx auto`, `--plan-for`, the catalog, the launchers.
13. Google's QAT files (Q4_0) only: a Gemma 4 file of other weight types is refused with one line that names the type.

Written so far (2026-12-26): step 2's shared part, with the 12B and 31B described (`zero/engine_gemma4.h`): layers of
two geometries, each with its own attention plan and kernels (`Engine::AttnDims`, `zero/gemm/strategies/attn.h`), int8
K / V on the sized prep, or f16 rows read by the shared float attention (`sized_float_scores`). Fast: int8 K / V, one
int8 pass; balanced: the same with two; precise: f16 K / V and two. Compiled for every GPU kind and checked
on the CPU; no GPU run yet, so its KL is not known.

Step 6 is written too, the same way untested on a GPU: the layers that read another layer's K / V (`AttnLayer::kv_from`,
no cache of their own, their `attn_prep` launched for q alone) and the per-layer embeddings (`zero/engine_ple.h`). On
one GPU; a prompt longer than a chunk runs chunk by chunk, not layer by layer.

Step 5 is written, untested on a GPU as well: the 26B's experts run before the layer's dense FFN on the path NemoChonk's
and Nemotron-H's take (`Hparams::moe_beside_ffn`, `Engine::experts_beside`), with a softmax router and a scale an
expert (moe.cl `-DESCALE -DNO_SHGATE`), GELU in every expert kernel and in the CPU's experts, and one kernel that norms
both outputs, joins them and adds them to the row (`post_norm_add -DPNA_BESIDE`). The router reads the experts' own
normed rows: their norm's weights are taken out of its columns at load, so no second norm runs. The expert cache, the
RAM tier and the CPU's experts are the shared ones. Its gate and up take decode + GEMM only on 16-lane XMX
(`moe_gemm_pad_on`: 704 rows padded to 768); the A770's wide expert tile for it is the Optimizer's to measure.

**The wide H8** (branch `feat/gemma4-h8-wide`, to be merged once its KL holds on prose and at 2,048 positions). In
balanced and precise the attention's and the feed-forward's products of prompt chunks from 512 tokens run in H8 on the
wide XMX tile, with the activations and the weights in two int8 planes and the three products in one launch, by default
on the kinds that have the tile (the B-series, Alchemist; `ARC_H8_DENSE=0`: off). No decoded copy of a weight stays on
the card then: such a copy took the product off the tile, and 3.5 to 3.9 GiB of an A770. E2B's rows of 1,536 values
take it too. Fast mode has it by the switch: `ARC_H8_DENSE=1` with one plane, `ARC_H8_Q2=1` beside it with the
activations in two, both made from the rows before their first rounding. `ARC_H8_ROLES` and `ARC_H8_LAYERS` keep H8 to
some matrices and layers. `make_tiny_gemma4 --embd 1536` writes a small model whose products are large enough for it.

**The drafter** (step 9's first part, branch `feat/gemma4-drafter`, untested on a GPU): Google's `mtp-*.gguf`, four
layers that read the K / V of the model's last sliding and last global layer (`zero/engine_draft_kv.h`). It has no
kernel and no layer code of its own: the shared attention, feed-forward and GEMVs at its own width and head count, in
every mode's K / V form. The one new property is `AttnLayer::lag`, a query one position past the last key it reads.
Each draft is one row, so none of its products is a prompt tile: DPAS, DPASW and H8 wide need several rows at a time,
and a one-row product waits for memory, not for arithmetic. The file is found next to the model or given with
`--mtp-model`; one that does not fit is said in one line and the model runs without it. Counted from the code: 53 to
61 launches a draft. Two drafts a step (three on the 26B), as before; to be measured again.

**Images** (step 11's first part, branch `feat/gemma4-images`, untested on a GPU): the two encoders of
`zero/vision_gemma4.h` on the shared encoder. The ViT of the 26B, 31B, E2B and E4B is a layer the shared code describes
(`Encoder::Desc::sandwich`: a norm on both sides of each block, a gated FFN, the small models' clamp ranges): q, k and v
one product, gate and up one, and a block's output norm in one launch with the next block's input norm. That is 9
launches a layer (10 with clamp ranges; a product on XMX or in H8 adds one that packs its rows), against 15 to 17 in
the old code. The 12B's has no layers and now runs on the GPU too, 8 launches a picture; it was on the CPU. In the
text model an image's rows see each other in the sliding-window layers (not on E2B and E4B), so such a picture goes in
as one pass (`forward_embd`, `joined`) through `attn_q8`, or the shared float attention in precise mode.
`tools/gemma4v_ref.cpp` is the f32 reference of both.

**Audio** (step 11's second part, branch `feat/gemma4-audio`, untested on a GPU): `zero/audio_gemma4.h`, the conformer
of E2B and E4B and the 12B's single product, both on the GPU (the 12B's was on the CPU). The matrix products, their
clamp ranges and the norm steps are the shared encoder's, so f16 DPAS and H8 wide (`ARC_VIT_H8`) reach them as they
reach the pictures. Three kernels are its own: the SiLU with its ranges, the attention over 12 keys and the convolution
module between its two products. A layer is 16 launches (one more a product on XMX, for its packed rows), against about
31 in the old code; the products alone are 8. The attention is not on DPAS: 12 keys a row are about 1 % of the layer's
multiplications. The log-mel and the two first convolutions stay on the CPU, their loops now in AVX2's reach. A clip's
rows are read in order, as text. `tools/gemma4a_ref.cpp` is the f32 reference of both.

**The server** (step 12's first part, branch `feat/gemma4-server`, not run on a GPU yet).
- `src/chat_gemma4.h` writes the prompt without the template's Jinja and reads the answer: reasoning, text, tool calls.
  `tests/test_gemma4_chat.cpp` compares it with the templates in the 12B's and the E4B's files, the same text in 13
  chats each. It leaves the template in one place: an earlier turn's tool round keeps its reasoning
  (`preserve_thinking: false` drops it), else the next user message has every tool result after it read again.
- A tool call is held to its tool's schema token by token (`tcon::GemmaCall`): the call syntax is read as JSON and
  checked by the JSON output's checker, from where the last token left it.
- A 12B's, 26B's or 31B's picture is one pass, so the prompt chunk is at least its largest picture
  (`EngineOptions::min_chunk`: 2,048 tokens on the 12B, 1,152 on the others), in `--ctx auto` too. With a smaller
  `--chunk` the pictures are made smaller, which the log says.
- The three modes in the model list and as `-fast` / `-precise`; slots, saved chats, the prompt cache and
  `--split layer` are the shared ones. A file that is not Google's Q4_0 is listed with the reason it cannot load.
- The E4B as a transcript model (`model: e4b`, `tools/server_whisper_asr.h`) and the launchers' entries (branch
  `feat/gemma4-launchers`).
- Missing: DFlash2, the web UI's choice of the E4B for transcripts and its checks.

**The splits** (step 10, not run on a GPU yet).
- By tensors (`zero/mgpu/engine_tp_shard.h`): one block of q heads a GPU, the same in every layer, each a power of two
  long and the longer ones first (16 heads over 3 GPUs: 8 / 4 / 4; `tp_rules::head_block`). A layer's kv heads are the
  ones its block reads: whole ones in the sliding layers, a part of one in the 12B's global layers, where the GPUs that
  share a kv head each keep its K / V. So every kernel sees an ordinary attention. The dense FFN by columns; the 26B's
  dense FFN whole on every GPU beside its divided experts, the per-layer values of E2B and E4B whole too.
- Its sums a layer: the attention's and the FFN's outputs before their norms; the 26B's attention and experts.
- The drafter runs on every GPU, as each holds a part of the K / V it reads: its q heads by the same blocks, its head by
  vocabulary rows, one sum a layer; the GPUs agree on each draft.
- By layers, E2B and E4B: a later stage makes the per-layer values itself from the tokens, and no cut comes after the
  second last layer with K / V of its own (`PpEngine::cut_before_shared`).
- `tests/test_split_sim` compares the three small models split with one GPU's logits, on one card.

**The encoders' products in H8 wide** (`ARC_VIT_H8`, `zero/gemm/strategies/enc_h8.h`): a third form beside the f16 one
and its DPAS form, for the layers of every image encoder, not Gemma's alone. The weights are rotated and rounded to int8
as they load, the rows as they come, and the product runs on the text model's wide tile: 16 lanes, or 8 with DPASW on
Alchemist, after the same start check, whatever the text model itself runs on. One pass, so its KL decides; off until
measured.

**The encoders' f16 products with DPASW** (`ARC_VIT_DPASW`, `vit_x.cl -DVX_DPASW`): on Alchemist the two sub-groups of a
fused pair took the same rows and each read all of them. With the split DPAS each reads half: 2.5 KB instead of 4.5 KB for
every 16 values a pair's row tile takes (64 rows a sub-group: 8 blocks of rows, 1 of weights). The same sums, so its rows
must equal the plain form's bit for bit. The encoders' attention keeps the plain DPAS: its rows stay in registers while
every key passes, so there is no read for the split to save.

**The drafters on XMX.** Gemma's own drafter runs one row at a time (above). DFlash2's products run over a block of 16
rows with a GEMV that reads each weight once; the tile on DPAS decodes the matrix to int8 in memory first. Which is
faster on the two cards is to be measured (`ARC_DFL_GEMV`) before a DPAS form of the 16-row product is written.

On Alchemist every XMX product takes the split form (DPASW, only on cards with fused EU pairs), the B-series the
16-lane wide tile: the dense products through `gemm_xw8.cl`, the experts and the attention through the shared kernels as
those get it, never through a kernel of Gemma's own. DPASW gave wrong results on an A770 in two kernels in November
(docs/xe2-tuning.md), so a form with it runs only after its start check against plain DPAS.

## The launch ceilings

The old code's counts (main 6331dcfa, the QAT Q4_0 files, the Developer's runs of 2026-12-26): the new path may not
start above them. Host time is the lowest of three runs.

| Model | Card | Launches a token | a 512 chunk | Activation bytes a token | a 512 chunk | Host a token |
|---|---|---|---|---|---|---|
| 12B | A770 | 672 | 1,479 | 24,209,344 | 20,437,541,312 | 570 us |
| 12B | B580 | 672 | 1,587 | 24,209,344 | 20,437,541,312 | 1,190 us |
| E4B | A770 | 728 | 893 | 7,618,240 | 4,244,048,704 | 590 us |
| E4B | B580 | 728 | 893 | 7,618,240 | 4,244,048,704 | 1,250 us |
| 26B | A770 | 753 | 1,193 | 7,964,928 | 4,146,108,608 | 2,080 us |
| 26B | B580 | 753 | 1,308 | 7,964,928 | 4,146,108,608 | 1,310 us |
| 31B | A770 | 838 | 2,253 | 43,643,328 | 41,819,647,808 | 1,520 us |
| 31B | B580 | 838 | 2,253 | 43,643,328 | 41,819,647,808 | 1,890 us |

The 31B's host times are from one run each on a busy computer: rough.

## Done when

Every mode of E4B, 12B, 26B and 31B is within its limit on a B580 and an A770, or the ledger says which is not and why;
the steps above are checked on the B580, the A770 and the 245K's iGPU; nothing is slower than the old Gemma 4 on those
three; and `docs/design-model-parity.md` has no "no" in Gemma 4's row. Other cards are for their owners to measure.
