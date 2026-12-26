// Gemma 4 (GGUF architecture gemma4), part of the Engine class: the model described in Hparams, run by the shared
// layers (layer_attn, layer_ffn) with no code of its own. docs/design-gemma4-new.md:
//  - a token's embedding times sqrt(n_embd) (embd_scale), an image's rows as they are;
//  - attention: q and k RMS-normed per head with weights, v without (v_norm), no output gate (attn_no_gate), the
//    scores not divided by sqrt(head) (attn_scale 1); RoPE over the whole head on NeoX's halves (rope_halves);
//  - two geometries (attn_layers): the sliding layers, 256-dim heads, their keys in a ring; every sixth layer global,
//    512-dim heads with fewer kv heads, its own RoPE base and frequency factors, V the K projection where the file has
//    no attn_v;
//  - the attention's and the FFN's outputs RMS-normed before the residual add (post_norms), the sum after the FFN times
//    a number of the layer's (Layer::out_scale); gelu(gate) * up in the FFN (ffn_gelu);
//  - E2B and E4B: values of each layer's own for every token (n_ple, zero/engine_ple.h), and the last layers read the
//    K / V of the last sliding or global layer that has its own (AttnLayer::kv_from);
//  - the 26B: experts beside each layer's dense FFN (moe_beside_ffn, zero/engine_streams.h experts_beside);
//  - the head: output_norm, the embeddings as the output matrix, a tanh softcap.
// llama.cpp's graph is the reference; tools/ref_forward.cpp's gemma4_layers follows it in f32 for the KL.

 public:
  // why this file cannot run here, empty where it can (the load, and the server's model list)
  // (Google's QAT files, whatever their name: every layer's matrices in Q4_0; the token and per-layer embeddings are
  //  Q6_K there, the norms and the 26B's routers F32. No other weight types: the user's decision, 2026-12-26)
  static std::string gemma4_refusal(const GgufFile& f) {
    const std::string a = "gemma4.";
    for (int il = 0, n = (int)std::min<int64_t>(4096, f.get_int(a + "block_count", 0)); il < n; ++il)
      for (const char* m : {"attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down",
                            "ffn_gate_up_exps", "ffn_down_exps", "inp_gate", "proj"}) {
        const std::string name = "blk." + std::to_string(il) + "." + m + ".weight";
        if (const GgufTensor* t = f.find(name); t && t->type != GGML_Q4_0)
          return "Gemma 4 runs from Google's QAT Q4_0 files only (huggingface.co/google, the "
                 "gemma-4-*-it-qat-q4_0-gguf repositories); " + name + " in this file is " + ggml_type_name(t->type);
      }
    return "";
  }

 private:
  void load_hparams_gemma4() {
    if (const std::string no = gemma4_refusal(f_); !no.empty()) throw std::runtime_error(no);
    if (opt.tp_size > 1)
      throw std::runtime_error("Gemma 4 does not run split by tensors yet: one GPU, or --split layer");
    const std::string a = hp.arch;
    auto I = [&](const std::string& k, int64_t def = -1) {
      int64_t v = f_.get_int(a + "." + k, def);
      if (v < 0) throw std::runtime_error("missing hparam " + k);
      return (int)v;
    };
    hp.n_layer = I("block_count");
    if (hp.n_layer <= 0 || hp.n_layer > 4096) throw std::runtime_error("invalid block_count in the GGUF");
    hp.n_embd = I("embedding_length");
    hp.n_ff = padded_k(I("feed_forward_length"));  // (the 26B's 2,112 as 2,304, zeros past it)
    hp.n_head = I("attention.head_count");
    hp.full_attn_interval = 1;  // (recurrent() is false for every layer)
    hp.eps = (float)f_.get_float(a + ".attention.layer_norm_rms_epsilon", 1e-6);
    hp.rope_halves = hp.attn_no_gate = hp.v_norm = hp.post_norms = hp.ffn_gelu = true;
    hp.gemma4 = true;  // (its rows in the modes' table)
    hp.attn_scale = 1.0f;
    hp.post_eps = hp.eps;
    hp.softcap = (float)f_.get_float(a + ".final_logit_softcapping", 0.0);
    tok_embd_ = &f_.get("token_embd.weight");
    if (tok_embd_->dims.size() < 2 || tok_embd_->dims[1] <= 0 || hp.n_head <= 0 || hp.n_embd <= 0)
      throw std::runtime_error("invalid model dimensions in the GGUF");
    if (tok_embd_->dims[0] != (uint64_t)hp.n_embd)  // (embed() reads n_embd values a row)
      throw std::runtime_error("token_embd.weight is not n_embd wide in the GGUF");
    hp.n_vocab = (int)tok_embd_->dims[1];
    hp.embd_scale = std::sqrt((float)hp.n_embd);
    // (each layer's geometry: 1 in the pattern a sliding layer, its keys in a ring of the window and a chunk, att_cap)
    const auto* pat = f_.get_ints(a + ".attention.sliding_window_pattern");
    const auto* kvs = f_.get_ints(a + ".attention.head_count_kv");  // (one a layer, or one number for all)
    if (!pat || (int)pat->size() != hp.n_layer || (kvs && (int)kvs->size() != hp.n_layer))
      throw std::runtime_error("missing or short sliding_window_pattern or head_count_kv in the GGUF");
    const int win = I("attention.sliding_window"), hdg = I("attention.key_length"), hds = I("attention.key_length_swa");
    const float base = (float)f_.get_float(a + ".rope.freq_base", 1e6),
                base_swa = (float)f_.get_float(a + ".rope.freq_base_swa", 1e4);
    const int n_kv = hp.n_layer - (int)f_.get_int(a + ".attention.shared_kv_layers", 0);  // (layers with their own)
    hp.n_ple = (int)f_.get_int(a + ".embedding_length_per_layer_input", 0);
    if ((hp.n_ple != 0 && hp.n_ple != 256) || n_kv < 1 || n_kv > hp.n_layer)
      throw std::runtime_error("unsupported Gemma 4 per-layer embedding size or shared layers");
    if (hp.n_ple && (opt.pp_begin > 0 || opt.pp_end >= 0))
      throw std::runtime_error("Gemma 4's E2B and E4B run on one GPU: their layer split is not written yet");
    if (hp.n_expert = (int)f_.get_int(a + ".expert_count", 0); hp.n_expert > 0) {
      hp.moe = hp.moe_std = hp.moe_beside_ffn = true;
      hp.n_embd_exp = hp.n_embd;  // (by the latent experts' path, on the residual's own width)
      hp.n_expert_used = I("expert_used_count");
      hp.n_ff_exp = I("expert_feed_forward_length");
      hp.n_ff_exp_pad = padded_k(hp.n_ff_exp);
      if (hp.n_expert % 16 || hp.n_expert > 4096 || hp.n_expert_used < 1 ||
          hp.n_expert_used > std::min(16, hp.n_expert) || hp.n_ff_exp <= 0 || hp.n_ff_exp % 32 || hp.n_ple)
        throw std::runtime_error("unsupported Gemma 4 expert shape");
    } else if (I("feed_forward_length") % 256) {
      throw std::runtime_error("unsupported Gemma 4 FFN width");
    }
    const GgufTensor* ff = f_.find("rope_freqs.weight");
    hp.attn_layers.assign(hp.n_layer, gemm::AttnLayer{});
    bool ok = win > 0 && hds == 256 && (hdg == 512 || hdg == 256) && I("rope.dimension_count", hdg) == hdg &&
              I("rope.dimension_count_swa", hds) == hds && hp.n_embd % 256 == 0 && hp.n_ff % 256 == 0 &&
              (!ff || ff->nelements() == (uint64_t)hdg / 2);
    int swa0 = -1;
    for (int il = 0; il < hp.n_layer; ++il) {
      gemm::AttnLayer& L = hp.attn_layers[il];
      const bool swa = (*pat)[il] != 0;
      const std::string p = "blk." + std::to_string(il) + ".";
      if (swa && swa0 < 0) swa0 = il;
      L.window = swa ? win : 0, L.ring = swa;
      L.nkv = kvs ? (int)(*kvs)[il] : I("attention.head_count_kv");
      L.hd = swa ? hds : hdg;
      L.rope_base = swa ? base_swa : base;
      L.rope_ff = !swa && ff;
      if (il >= n_kv) {
        L.kv_from = n_kv - (swa ? 2 : 1);
        ok = ok && L.kv_from >= 0 && ((*pat)[L.kv_from] != 0) == swa && hp.attn_layers[L.kv_from].nkv == L.nkv;
        if (!ok) break;
      }
      const bool own = L.kv_from < 0;
      L.v_is_k = own && !f_.find(p + "attn_v.weight");
      // (the q heads a kv head: what attn_q8 and the decode take, a power of two up to 32)
      ok = ok && L.nkv > 0 && hp.n_head % L.nkv == 0 && gemm::attn_pow2(hp.n_head / L.nkv) && hp.n_head / L.nkv <= 32 &&
           (hp.n_head * L.hd) % 256 == 0 && (!own || f_.find(p + "attn_k.weight")) &&
           f_.find(p + "post_ffw_norm.weight");
    }
    if (!ok || swa0 < 0) throw std::runtime_error("unsupported Gemma 4 dimensions or tensors");
    // (the model's own numbers: a sliding layer's. What is read outside a layer takes the layers' own, att_nkv, att_hd)
    hp.n_head_kv = hp.attn_layers[swa0].nkv;
    hp.head_dim = hp.n_rot = hds;
    hp.rope_base = base_swa;
  }
