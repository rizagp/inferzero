// AR4_128 / AR4_64 (AutoRound INT4 experts, pull request #22; AR4_64 2026-12-10): writes the hybrid package's GGUF.
// Every tensor of the Unsloth source (Flash Next's UD-Q4_K_XL, Qwen4 35B-A3B's UD-IQ4_XS) but the routed experts is
// kept byte for byte, with its metadata and tokenizer; the expert tensors (144 / 123) become virtual AR4 ones (no data
// here), whose records tools/import_autoround_experts.cpp writes into the separate expert file named EXPERTS_BASENAME.
// usage: import_autoround_pack SOURCE.gguf OUTPUT.gguf EXPERTS_BASENAME SOURCE_REVISION
// (SOURCE_REVISION: the AutoRound checkpoint's revision, kept as inferzero.autoround.revision)
#include "../zero/gguf_pack.h"
#include <cstring>

int main(int argc, char** argv) {
  const char* usage = "usage: import_autoround_pack SOURCE.gguf OUTPUT.gguf EXPERTS_BASENAME SOURCE_REVISION";
  if (argc > 1 && (!strcmp(argv[1], "--help") || !strcmp(argv[1], "-h"))) {
    printf("%s\n"
           "Writes the AutoRound hybrid package's GGUF: every tensor of SOURCE.gguf (Flash Next's UD-Q4_K_XL or Qwen4\n"
           "35B-A3B's UD-IQ4_XS GGUF) but the routed experts, byte for byte; the experts are named as AR4 tensors\n"
           "(AR4_128 / AR4_64) of the expert file\n"
           "EXPERTS_BASENAME (a file name without a folder, next to OUTPUT.gguf), which import_autoround_experts\n"
           "writes. SOURCE_REVISION: the AutoRound checkpoint's revision, kept in the package. OUTPUT.gguf must not\n"
           "exist yet. scripts\\autoround.ps1 runs both.\n",
           usage);
    return 0;
  }
  std::string created;  // (the .tmp once it exists: removed when a step after that fails)
  try {
    if (argc != 5) throw std::runtime_error(usage);
    namespace fs = std::filesystem;
    if (fs::exists(argv[2])) throw std::runtime_error("refusing to overwrite an existing model");
    const std::string expert_name = argv[3];
    if (expert_name.empty() || expert_name.find_first_of("/\\:") != std::string::npos)
      throw std::runtime_error("expert file must be a basename");

    // the source: Flash Next, 48 layers of 512 experts (AR4_128), or Qwen4 35B-A3B, 40 layers and its MTP block of
    // 256 experts (AR4_64, 2026-12-10; the MTP block's experts are the checkpoint's mtp.layers.0)
    // (Intel's Qwen4, AR4_128, 2026-12-10: no MTP experts in the checkpoint; blk.40's stay at the GGUF's own type, the
    //  expert file's layer 40 holds them as the source has them; told apart from urakozz's by SOURCE_REVISION)
    struct Kind {
      int64_t blocks, experts, embd; uint32_t type; size_t tensors; const char* model; const char* revision;
      const char* own_prefix;  // (expert tensors kept at the GGUF's type, or nullptr)
    };
    const Kind kinds[3] = {{48, 512, 2560, GGML_AR4_128, 144, "Intel/Qwen3.8-Flash-Next-W4A16-AutoRound", nullptr, nullptr},
                           {41, 256, 2048, GGML_AR4_64, 123, "urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ",
                            "75250730d420e2bfe6abe0e311fd7f9ee3ec60ce", nullptr},
                           {41, 256, 2048, GGML_AR4_128, 123, "intel-ai/Qwen4-35B-A3B-W4A16-AutoRound",
                            "4cfff8f7c9e6208f679c7a5b2edffae74fe53a35", "blk.40."}};
    GgufFile src(argv[1]);
    const Kind* kind = nullptr;
    if (src.get_str("general.architecture") == "qwen4exp")
      for (const Kind& k : kinds)
        if (src.get_int("qwen4exp.block_count") == k.blocks && src.get_int("qwen4exp.expert_count") == k.experts &&
            src.get_int("qwen4exp.embedding_length") == k.embd && (!k.revision || !strcmp(k.revision, argv[4])))
          kind = &k;
    if (!kind)
      throw std::runtime_error("expected Flash Next 48-layer/512-expert or Qwen4 35B-A3B 41-block/256-expert source with "
                               "a pinned Qwen4 revision (urakozz's or Intel's)");

    // the tensors kept, and the virtual expert tensors' names, types and dims (4 per tensor, 0 past its rank)
    std::vector<const GgufTensor*> keep;
    std::vector<std::string> names;
    std::vector<int64_t> types, dims;
    for (const auto& tensor : src.tensors) {
      if (zpack::is_expert_tensor(tensor.name)) {
        if (tensor.dims.size() != 3 || (int64_t)tensor.dims[2] != kind->experts) throw std::runtime_error("unexpected expert shape");
        names.push_back(tensor.name);
        const bool own = kind->own_prefix && tensor.name.rfind(kind->own_prefix, 0) == 0;
        types.push_back(own ? tensor.type : kind->type);
        for (int d = 0; d < 4; ++d) dims.push_back(d < (int)tensor.dims.size() ? tensor.dims[d] : 0);
      } else {
        if (!tensor.data) throw std::runtime_error("source has virtual non-expert data");
        keep.push_back(&tensor);
      }
    }
    if (names.size() != kind->tensors)
      throw std::runtime_error("expected " + std::to_string(kind->tensors) + " target expert tensors");
    std::vector<std::string> keys;  // (the source's metadata but its split.* and inferzero.* keys)
    for (const auto& key : src.kv_order)
      if (key.rfind("split.", 0) != 0 && key.rfind("inferzero.", 0) != 0) keys.push_back(key);

    // the GGUF (version 3): header, metadata (the source's + 8 of the package's), tensor infos, data
    const std::string temporary = std::string(argv[2]) + ".tmp";
    zpack::Writer out(temporary);
    created = temporary;
    out.put<uint32_t>(0x46554747);  // "GGUF"
    out.put<uint32_t>(3);
    out.put<uint64_t>(keep.size());
    out.put<uint64_t>(keys.size() + 8);
    for (const auto& key : keys) {
      const auto ty = src.kv_types.at(key);
      zpack::put_kv(out, key, ty.first, ty.second, src.kv.at(key));
    }
    // (GGUF value types: 4 uint32, 8 string, 9 array, 11 int64)
    zpack::put_kv(out, "inferzero.package", 4, 0, GgufValue((int64_t)1));
    zpack::put_kv(out, "inferzero.experts_file", 8, 0, GgufValue(expert_name));
    zpack::put_kv(out, "inferzero.source", 8, 0, GgufValue(fs::absolute(argv[1]).string()));
    zpack::put_kv(out, "inferzero.virtual.names", 9, 8, GgufValue(names));
    zpack::put_kv(out, "inferzero.virtual.types", 9, 4, GgufValue(types));
    zpack::put_kv(out, "inferzero.virtual.dims", 9, 11, GgufValue(dims));
    zpack::put_kv(out, "inferzero.autoround.model", 8, 0, GgufValue(std::string(kind->model)));
    zpack::put_kv(out, "inferzero.autoround.revision", 8, 0, GgufValue(std::string(argv[4])));
    const uint64_t align = src.get_int("general.alignment", 32);
    uint64_t offset = 0;
    for (const auto* t : keep) {
      out.str(t->name);
      out.put<uint32_t>((uint32_t)t->dims.size());
      for (auto d : t->dims) out.put<uint64_t>(d);
      out.put<uint32_t>(t->type);
      out.put<uint64_t>(offset);
      offset += (t->nbytes + align - 1) / align * align;
    }
    out.pad(align);
    for (const auto* t : keep) {
      out.put(t->data, t->nbytes);
      out.pad(align);
    }
    fprintf(stderr, "hybrid package: %zu unchanged tensors, %zu virtual expert tensors, %.3f GiB\n", keep.size(),
            names.size(), out.pos() / 1073741824.0);
    out.close();  // (throws when the last bytes did not reach the disk: no rename then)
    fs::rename(temporary, argv[2]);  // (written under .tmp first: a failed run leaves no half model)
    return 0;
  } catch (const std::exception& error) {
    fprintf(stderr, "import_autoround_pack: %s\n", error.what());
    // (the Writer is closed by now, its destructor ran when the exception left the try block)
    if (!created.empty()) {
      std::error_code ec;
      std::filesystem::remove(created, ec);
    }
    return 1;
  }
}
