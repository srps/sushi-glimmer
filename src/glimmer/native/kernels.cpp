// Dispatch the release's generated MSL using Sushi's own MLX runtime. No
// ExecuTorch interpreter, server or weight blobs are linked into this binary.
#include "kernels.h"
#include "MLXCacheKernels.h"
#include "codec.inc"
#include <mlx/backend/metal/metal.h>
#include <map>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <tuple>

namespace glimmer {
using namespace mx;
namespace et = executorch::backends::mlx;
using Names = std::vector<std::string>;
using Key = std::array<int, 4>;
using Grid = std::array<int, 3>;
using Types = std::vector<Dtype>;
using Shapes = std::vector<Shape>;
using Args = std::vector<std::pair<std::string, fast::TemplateArg>>;
Dispatch dispatch;
std::string_view gpu_name() {
  static const auto name = std::get<std::string>(device_info(Device::gpu).at("device_name"));
  return name;
}
bool has_nax() {
  static const bool value = metal::is_nax_available();
  return value;
}
namespace {
Dtype dtype(int t) {
  switch (t) {
  case 0:
    return uint8;
  case 1:
    return int8;
  case 2:
    return int16;
  case 3:
    return int32;
  case 4:
    return int64;
  case 5:
    return float16;
  case 6:
    return float32;
  case 15:
    return bfloat16;
  default:
    throw std::runtime_error("Unknown ET dtype");
  }
}
struct Program {
  fast::CustomKernelFunction fn;
  Grid grid, tg;
  Shapes shapes;
  Types types;
  Arrays run(const Arrays &ins, const Shapes &dims, Grid g, const Args &args = {},
             int threads = 0) const {
    return fn(ins, dims, types, {g[0], g[1], g[2]}, {threads ? threads : tg[0], tg[1], tg[2]}, args,
              std::nullopt, false, {});
  }
  Arrays exact(const Arrays &ins, int n, int m) const {
    if (types.back() == bfloat16)
      return run(ins, {{m, n}}, grid);
    return run(ins, shapes, grid);
  }
};
struct Pipelines {
  std::map<Key, Program> data, legacy;
  void add(bool nax, Key key, const char *name, const Names &ins, const Names &outs, const char *source,
           const char *header, Grid grid, Grid tg, Shapes shapes, std::vector<int> types) {
    Program p{fast::metal_kernel(name, ins, outs, source, header), grid, tg, std::move(shapes), {}};
    for (int t : types)
      p.types.push_back(dtype(t));
    (nax ? data : legacy).emplace(key, std::move(p));
  }
  Pipelines() {
#include "linears.inc"
  }
};
// Same FP16 safety check as ExecuTorch's packed_int4_linear._qmm_fp16_divisor.
// Bound |integer activation| by 127. Only inspect each packed nibble if
// the two endpoints of a group cannot rule out FP16 accumulation overflow.
// Zero requests the wide FP32 coefficient path.
int qmm_divisor(const array &codes, const array &scales, const array &offsets) {
  const float16_t *s = scales.data<float16_t>(), *o = offsets.data<float16_t>();
  const auto *w = reinterpret_cast<const uint8_t *>(codes.data<uint32_t>());
  auto rounded = [](float v) { return float(float16_t(v)); };
  auto bound = [&](float v) {
    v = std::abs(v);
    return std::max(v, rounded(v));
  };
  constexpr double limit = 65504. * (1. - 1. / 1024.) / 127.;
  double worst = 0;
  int groups = scales.shape(1);
  for (int row = 0; row < scales.shape(0); ++row) {
    double peak = 0;
    for (int g = 0; g < groups; ++g) {
      int j = row * groups + g;
      float b = rounded(float(s[j]) * float(o[j]));
      if (!std::isfinite(b))
        return 0;
      peak += std::max(bound(b), bound(15.f * float(s[j]) + b)) * 256.;
    }
    if (peak < limit)
      continue;
    double sum = 0;
    for (int g = 0; g < groups; ++g) {
      int j = row * groups + g;
      float a = s[j], b = rounded(a * float(o[j]));
      for (int t = 0; t < 128; ++t) {
        uint8_t q = w[j * 128 + t];
        sum += bound((q & 15) * a + b) + bound((q >> 4) * a + b);
      }
    }
    worst = std::max(worst, sum);
    if (worst >= 8 * limit)
      return 0;
  }
  if (worst < limit)
    return 1;
  int divisor = worst < 2 * limit ? 2 : worst < 4 * limit ? 4 : 8;
  for (size_t i = 0; i < scales.size(); ++i) {
    float a = s[i], b = rounded(a * float(o[i]));
    if (rounded(a / divisor) * divisor != a || rounded(b / divisor) * divisor != b)
      return 0;
  }
  return divisor;
}

} // namespace
Weight::Weight(array w, array s, array o, bool use_nax)
    : codes(view(w, uint32)), scale(s), offset(o), group_scale(contiguous(transpose(s))),
      group_offset(contiguous(transpose(o))), nax(use_nax) {
  if (w.ndim() != 2 || w.dtype() != uint8 || s.dtype() != float16 || o.dtype() != float16 ||
      s.shape() != Shape{w.shape(0), w.shape(1) / 128} || o.shape() != s.shape() || w.shape(1) % 128)
    throw std::invalid_argument("Invalid INT4 weights");
  eval(codes, scale, offset, group_scale, group_offset);
  if (!nax) {
    divisor = qmm_divisor(codes, scale, offset);
    auto a = divisor ? scale : astype(scale, float32);
    affine_scale = repeat(a, 2, 1);
    affine_bias = repeat(a * offset, 2, 1);
    eval(*affine_scale, *affine_bias);
  }
}
// Unfused numerical check. Model execution always uses the selected device path.
array Weight::reference(const array &x) const {
  auto f = astype(x, float32);
  auto s =
      astype(astype(maximum(max(abs(f), -1, true) / 127.f, array(1.f / 16777216.f)), float16), float32);
  auto a = astype(clip(round(f / s), array(-127.f), array(127.f)) * s, bfloat16);
  return astype(quantized_matmul(astype(a, float16), codes, repeat(scale, 4, 1),
                                 repeat(offset * scale, 4, 1), true, 64, 4),
                bfloat16);
}
array Weight::operator()(const array &x) const {
  const int m = x.shape(0), n = codes.shape(0), k = codes.shape(1) * 8;
  if (x.ndim() != 2 || x.shape(1) != k || m < 1 || x.dtype() != bfloat16 || n % 64)
    throw std::runtime_error("Unsupported target activation");
  static const Pipelines pp;
  const auto &db = nax ? pp.data : pp.legacy;
  auto found = db.find({n, k, m, 0});
  const bool pinned = dispatch.helion && found != db.end();
  if (pinned)
    ++dispatch.linear;
  else
    ++dispatch.fallback;
  if (!nax) {
    if (pinned) {
      auto a = found->second.exact({x}, n, m);
      auto &mat = db.at({n, k, m, 1});
      if (m <= 4)
        return mat.exact({a[0], codes, group_scale, group_offset, a[1]}, n, m)[0];
      return mat.exact({codes, group_scale, group_offset, a[0], a[1]}, n, m)[0];
    }
    auto a =
        pp.data.at({0, 0, 0, 0})
            .run({x}, {{m, k}, {m, 1}}, {256, m, 1}, {{"K", k}, {"DIVISOR", std::max(divisor, 1)}});
    auto y = quantized_matmul(a[0], codes, *affine_scale, *affine_bias, true, 128, 4);
    return astype(y * a[1], bfloat16);
  }
  if (pinned && m == 16) {
    auto a = found->second.exact({x}, n, m);
    Arrays args = {codes, a[0], group_offset, a[1], group_scale};
    auto last = db.find({n, k, m, 2});
    if (last == db.end())
      args.push_back(a[2]);
    auto part = db.at({n, k, m, 1}).exact(args, n, m)[0];
    if (last == db.end())
      return part;
    return last->second.exact({part, a[2]}, n, m)[0];
  }
  if (pinned || m <= 4) {
    auto a = db.at({0, 0, 0, 0}).run({x}, {{m, k}, {m, 1}}, {256, m, 1}, {{"K", k}, {"DIVISOR", 1}});
    if (pinned) {
      if (m <= 4)
        return found->second.exact({a[0], codes, group_scale, group_offset, a[1]}, n, m)[0];
      return found->second.exact({codes, group_scale, group_offset, a[0], a[1]}, n, m)[0];
    }
    // NAX QMV has a separate four-row grid and thread group.
    if (m == 4) {
      int lanes = k >= 16384 ? 32 : 8;
      return db.at({0, 0, 0, 1})
          .run({a[0], codes, scale, offset, a[1]}, {{m, n}}, {n * lanes, 1, 1},
               {{"N", n}, {"K", k}, {"KL", lanes}, {"GS", 256}, {"NV", 4}, {"VPL", 16}}, 64)[0];
    }
    return db.at({0, 0, 0, 1})
        .run({a[0], codes, scale, offset, a[1]}, {{m, n}}, {n * 32, m, 1},
             {{"N", n}, {"K", k}, {"KL", 32}, {"GS", 256}, {"NV", 1}, {"VPL", k >= 16384 ? 16 : 8}},
             128)[0];
  }
  int blocks = (m + 63) / 64, r = 64 * blocks, g = k / 256;
  auto a = db.at({0, 0, 0, 2}).run({x}, {{r}, {r, k}, {g, r}}, {256, r, 1}, {{"K", k}, {"G", g}});
  return db.at({0, 0, 0, 3})
      .run({a[1], a[0], a[2], codes, group_scale, group_offset, x}, {{m, n}}, {2 * n, blocks, 1},
           {{"N", n}, {"K", k}, {"G", g}})[0];
}
// Q4_1 uses a signed minimum in real units. Select the nibbles
// with the unrounded delta and round delta/min to FP16 only for storage.
// Keep adjacent pairs in a byte, as in MLXKVCodec, not the GGML file layout.
KV compress(const array &k, const array &v, KvFormat format) {
  static auto q41 = fast::metal_kernel("sushi_q41_write", {"k", "v"}, {"kc", "kp", "vc", "vp"}, R"(
   #pragma clang fp contract(off)
   uint e=thread_position_in_grid.x;
   uint size=k_shape[0]*k_shape[1]*k_shape[2]*k_shape[3];
   bool second=e>=size;
   uint i=second?e-size:e;
   float x=float(second?v[i]:k[i]);
   float lo=simd_min(isnan(x)?FLT_MAX:x);
   float hi=simd_max(isnan(x)?-FLT_MAX:x);
   float d=(hi-lo)/15.0f;
   float id=d==0.f?0.f:1.f/d;
   float q=floor((x-lo)*id+0.5f);
   uint code=isnan(q)?0u:uint(clamp(q,0.f,15.f));
   uint odd=simd_shuffle_down(code,1);
   device uchar* codes=second?vc:kc;
   device half* params=second?vp:kp;
   if((thread_index_in_simdgroup&1)==0)codes[i/2]=uchar(code|(odd<<4));
   if(thread_index_in_simdgroup==0){
    params[i/16]=half(d);
    params[i/16+1]=half(lo);
   }
 )");
  static auto fn = fast::metal_kernel("sushi_gs32_write", {"k", "v"}, {"kc", "kp", "vc", "vp"},
                                      kQ4Gs32Zpf16WriteSource);
  Shape c = k.shape(), p = c;
  c.back() /= 2;
  p.back() /= 16;
  return (format == KvFormat::Q4_1 ? q41 : fn)({k, v}, {c, p, c, p}, {uint8, float16, uint8, float16},
                                               {int(k.size() * 2), 1, 1}, {256, 1, 1}, {}, std::nullopt,
                                               false, {});
}
KV decompress(const KV &kv, int start, int n, KvFormat format) {
  static auto q41 =
      fast::metal_kernel("sushi_q41_read", {"kc", "kp", "vc", "vp", "range"}, {"ko", "vo"}, R"(
   #pragma clang fp contract(off)
   uint e=thread_position_in_grid.x;
   uint n=range[1],words=n*2*16;
   bool second=e>=words;
   uint i=second?e-words:e;
   uint row=i/16;
   uint h=row/n, t=uint(range[0])+row%n, j=8*(i%16);
   const device uchar* codes=second?vc:kc;
   const device half* params=second?vp:kp;
   const constant int64_t* cs=second?vc_strides:kc_strides;
   const constant int64_t* ps=second?vp_strides:kp_strides;
   int64_t ci=h*cs[1]+t*cs[2]+j/2;
   int64_t pi=h*ps[1]+t*ps[2]+2*(j/32);
   float d=params[pi],lo=params[pi+1];
   device T* dst=second?vo:ko;
   for(uint z=0;z<4;z++){
    uchar pair=codes[ci+z];
    dst[8*i+2*z]=T(float(pair&15)*d+lo);
    dst[8*i+2*z+1]=T(float(pair>>4)*d+lo);
   }
 )",
                         "", false);
  static auto fn = fast::metal_kernel("sushi_gs32_read", {"kc", "kp", "vc", "vp", "range"},
                                      {"ko", "vo"}, kQ4Gs32Zpf16ReadSource, "", false);
  Shape shape{1, 2, n, 128};
  return (format == KvFormat::Q4_1 ? q41 : fn)(
      {kv[0], kv[1], kv[2], kv[3], array({start, n})}, {shape, shape}, {bfloat16, bfloat16},
      {64 * n, 1, 1}, {std::min(256, 64 * n), 1, 1}, {{"T", bfloat16}}, std::nullopt, false, {});
}
namespace {
// Do not route by GPU generation or by shape alone. The M4 and M5 Q4
// programs use incompatible matrix register layouts. Respect the capture
// device and explicitly listed alternatives in each generated registry.
const std::vector<const et::CacheAttentionKernel *> &supported_chains() {
  static const auto chains = [] {
    std::vector<const et::CacheAttentionKernel *> active;
    auto device = gpu_name();
    for (const auto &group : et::cache_kernel_sets()) {
      if (group.chip != device && std::find(group.also_runs_on.begin(), group.also_runs_on.end(),
                                            device) == group.also_runs_on.end())
        continue;
      for (const auto &chain : group.chains)
        active.push_back(&chain);
    }
    return active;
  }();
  return chains;
}
} // namespace
size_t available_cache_chains() {
  return supported_chains().size();
}
// Each attention call is scoped to one sequence. The flat buffer or
// absolute-position ring already includes the speculative rows for this call.
std::optional<array> helion_attention(const array &q, const KV &kv, int pos, int window) {
  if (!dispatch.attention_enabled || q.dtype() != bfloat16 || q.shape(0) != 1 || q.shape(1) != 32 ||
      q.shape(3) != 128)
    return {};
  int rows = q.shape(2), slots = kv[0].shape(2);
  bool packed = kv.size() == 4;
  if (kv[0].shape() != Shape{1, 2, slots, packed ? 64 : 128} ||
      kv[0].dtype() != (packed ? uint8 : bfloat16))
    return {};
  for (const auto *entry : supported_chains()) {
    const auto &chain = *entry;
    if (chain.window != window || chain.kv_storage != int(packed) || pos < chain.start_lo ||
        pos > chain.start_hi || rows < chain.rows_lo || rows > chain.rows_hi ||
        slots < chain.slots_lo || slots > chain.slots_hi)
      continue;
    std::vector<Arrays> results;
    for (auto &l : chain.launches) {
      static std::map<const et::CacheKernelLaunch *, fast::CustomKernelFunction> kernels;
      auto &fn = kernels[&l];
      if (!fn) {
        std::string header;
        for (auto part : l.header) {
          if (!header.empty())
            header += "\n\n";
          header += part;
        }
        fn = fast::metal_kernel(std::string(l.name), l.input_names, l.output_names,
                                std::string(l.source), header);
      }
      auto shape = [&](const auto &func) {
        auto dims = func(rows, slots);
        return Shape(dims.begin(), dims.end());
      };
      Arrays ins;
      Shapes outs;
      Types types;
      for (auto &in : l.inputs) {
        using S = et::CacheKernelSource;
        auto input = [&]() -> array {
          switch (in.source) {
          case S::Q:
            return q;
          case S::K:
            return kv[0];
          case S::V:
            return kv[packed ? 2 : 1];
          case S::KParams:
            return kv.at(1);
          case S::VParams:
            return kv.at(3);
          case S::Positions:
            return arange(pos, pos + rows, int64);
          case S::Output:
            return results.at(in.launch).at(in.index);
          }
          throw std::runtime_error("unknown attention input");
        }();
        if (in.view_dtype >= 0)
          input = view(input, dtype(in.view_dtype));
        ins.push_back(reshape(input, shape(in.shape)));
      }
      for (auto &dims : l.output_shapes)
        outs.push_back(shape(dims));
      for (auto t : l.output_dtypes)
        types.push_back(dtype(t));
      auto g = l.grid(rows, slots), t = l.threadgroup;
      results.push_back(
          fn(ins, outs, types, {g[0], g[1], g[2]}, {t[0], t[1], t[2]}, {}, std::nullopt, false, {}));
    }
    ++dispatch.attention;
    if (packed)
      ++dispatch.compressed;
    return reshape(results.at(chain.result_launch).at(chain.result_index), q.shape());
  }
  return {};
}
// These Sushi fusion kernels replace elementwise chains around the
// exported programs. Their rounding points are independently tested.
Arrays fused_qk(const array &projected, const array &c, const array &s, bool rotary) {
  int n = projected.shape(0);
  if (projected.shape() != Shape{n, 8704} || projected.dtype() != bfloat16 ||
      c.shape() != Shape{n, 64} || s.shape() != c.shape() || c.dtype() != float32 ||
      s.dtype() != float32)
    throw std::invalid_argument("bad Glimmer Q/K projection");
  // One SIMD group normalizes a 128-wide head. Each thread rotates two
  // pairs and stores in [1,H,T,D] order, all requests in the same dispatch.
  static auto fn = fast::metal_kernel("sushi_glimmer_heads", {"x", "cosine", "sine"}, {"q", "k"}, R"(
  #pragma clang fp contract(off)
  uint i=thread_position_in_grid.x;
  uint h=(i/32)%34, row=i/(32*34), lane=i%32;
  uint n=x_shape[0];
  uint input=row*8704+h*128+4*lane;
  float a[4],sum=0.f;
  for(uint j=0;j<4;++j){a[j]=float(x[input+j]);sum+=a[j]*a[j];}
  float inv=metal::precise::rsqrt(simd_sum(sum)/128.f+1e-5f);
  for(uint j=0;j<4;++j){
   a[j]=float(bfloat(a[j]*inv));
   if(h<32)a[j]=float(bfloat(a[j]*3.87f));
  }
  uint base=((h<32?h:h-32)*n+row)*128+4*lane;
  device bfloat* dst=h<32?q:k;
  for(uint j=0;j<4;j+=2){
   if(ROPE){
    uint f=row*64+2*lane+j/2;
    float co=cosine[f],si=sine[f];
    dst[base+j]=bfloat(a[j]*co-a[j+1]*si);
    dst[base+j+1]=bfloat(a[j]*si+a[j+1]*co);
   }else{
    dst[base+j]=bfloat(a[j]);
    dst[base+j+1]=bfloat(a[j+1]);
   }
  }
 )");
  return fn({projected, c, s}, {{1, 32, n, 128}, {1, 2, n, 128}}, {bfloat16, bfloat16},
            {n * 34 * 32, 1, 1}, {128, 1, 1}, {{"ROPE", int(rotary)}}, std::nullopt, false, {});
}
array fused_swiglu(const array &gu) {
  const int m = gu.shape(0);
  if (gu.shape() != Shape{m, 39936} || gu.dtype() != bfloat16)
    throw std::invalid_argument("bad Glimmer gate/up projection");
  static auto fn = fast::metal_kernel("sushi_glimmer_swiglu", {"gu"}, {"out"}, R"(
   #pragma clang fp contract(off)
   uint i=thread_position_in_grid.x;
   uint j=i+19968*(i/19968);
   float a=float(gu[j]);
   float sig=1.f/(1.f+metal::precise::exp(metal::abs(a)));
   out[i]=bfloat((a*(a<0.f?sig:1.f-sig))*float(gu[j+19968]));
 )");
  return fn({gu}, {{m, 19968}}, {bfloat16}, {m * 19968, 1, 1}, {256, 1, 1}, {}, std::nullopt, false,
            {})[0];
}
// Single-precision RMS and gains with a single rounding before residual
// addition. Keep the 4-value, 32-SIMD-group MLX reduction order.
array fused_norm(const array &x, const array &gain, const std::optional<array> &residual) {
  int m = x.shape(0);
  if (x.shape() != Shape{m, 6656} || x.dtype() != bfloat16 || gain.shape() != Shape{6656} ||
      gain.dtype() != float32 ||
      (residual && (residual->shape() != x.shape() || residual->dtype() != bfloat16)))
    throw std::invalid_argument("bad Glimmer RMS normalization");
  static auto fn = fast::metal_kernel("sushi_glimmer_norm", {"x", "gain", "residual"}, {"out"}, R"(
   #pragma clang fp contract(off)
   threadgroup float sums[32];
   threadgroup float inv;
   uint row=thread_position_in_grid.x/1024;
   uint t=thread_position_in_grid.x%1024;
   uint col=t*4, base=row*6656+col;
   float sum=0.f;
   float u[8];
   for(uint i=0;i<4;++i){
    u[i]=float(x[base+i]);
    sum+=u[i]*u[i];
   }
   if(col+4096<6656)for(uint i=0;i<4;++i){
    u[i+4]=float(x[base+4096+i]);
    sum+=u[i+4]*u[i+4];
   }
   float block=simd_sum(sum);
   if(t%32==0)sums[t/32]=block;
   threadgroup_barrier(mem_flags::mem_threadgroup);
   if(t<32){
    float total=simd_sum(sums[t]);
    if(t==0)inv=metal::precise::rsqrt(total/6656.f+(ADD?1e-8f:1e-5f));
   }
   threadgroup_barrier(mem_flags::mem_threadgroup);
   for(uint i=0;i<8;++i){
    uint j=(i%4)+(i/4)*4096;
    if(col+j<6656){
     bfloat norm=bfloat((u[i]*inv)*gain[col+j]);
     out[base+j]=ADD?bfloat(float(residual[base+j])+float(norm)):norm;
    }
   }
 )");
  return fn({x, gain, residual ? *residual : x}, {x.shape()}, {bfloat16}, {m * 1024, 1, 1},
            {1024, 1, 1}, {{"ADD", int(residual.has_value())}}, std::nullopt, false, {})[0];
}
} // namespace glimmer
