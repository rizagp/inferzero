// A part of class Engine (zero/engine.h), included inside the class body by zero/gemm/layer.h: the steps in front of
// a product that end in its int8 activations, one launch each (docs/design-shared-gemm.md 3.7, way 2). quant_rows
// (zero/engine.h) quantizes rows alone. For models with LayerNorm and GELU: the encoders with Encoder::Desc::joined
// (zero/encoder.h) and Whisper's decoder. The norms' and biases' vectors are f32.

// x's rows through a LayerNorm (w, b; eps 1e-5) into the next product's activations; with y: x += y + yb first, the
// residual of the projection before it. Mp rows, those from T on as zeros
void ln_res_quant(const char* name, cl_mem x, cl_mem y, cl_mem yb, int K, int Mp, int T, cl_mem w, cl_mem b) {
  cl_kernel k = kernel("ops", "", "ln_res_quant");
  int res = y ? 1 : 0, kk = K, mm = Mp, tt = T, a32 = 1;
  // (without a residual the kernel reads neither: any buffer stands for them)
  set_args(k, 0, x, y ? y : x, y ? yb : w, res, kk, mm, tt, w, b, aq_, asc_, absum_, a32);
  size_t g[2] = {256, (size_t)Mp}, l[2] = {256, 1};
  run(name, k, 2, g, l);
  h8_last_K_ = -1;  // (new rows in aq_, as quant_rows notes)
}
// GELU (erf) of h's rows + b into the next product's activations
void bias_gelu_quant(const char* name, cl_mem h, cl_mem b, int K, int Mp, int T) {
  cl_kernel k = kernel("ops", "", "bias_gelu_quant");
  int kk = K, mm = Mp, tt = T, a32 = 1;
  set_args(k, 0, h, kk, b, mm, tt, aq_, asc_, absum_, a32);
  size_t g[2] = {256, (size_t)Mp}, l[2] = {256, 1};
  run(name, k, 2, g, l);
  h8_last_K_ = -1;
}
