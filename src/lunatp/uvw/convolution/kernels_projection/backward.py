"""Fused UVW input and projection gradients with bounded on-chip state."""

from functools import lru_cache

import torch

from .backward_projection import CUDA_HEADERS, PARAMETER_FEATURE_TILE, pair_parameter_tiles, parameter_source
from .backward_projection import run as projection_backward
from .double_backward import run_edge as projected_edge_adjoint, run_first_moments
from .utils import RECEIVER_ROWS, forward_shards, forward_stats, weight_specs
from .....utils.extension import get_cuda_arch, get_device_properties, load_cuda_extension, shared_memory_budget
from .....utils.precision import float_literal


def ceildiv(value, divisor):
    return (value + divisor - 1) // divisor


def geometry(spec, features, nodes, extra_bias=False, reuse_moment=False):
    components = spec['d3']
    rows = 1 << max(0, (nodes * components - 1).bit_length())
    if reuse_moment:
        # Four row groups per warp in the projection microtile.
        rows = ceildiv(nodes * components, 4) * 4
    columns = features * 16
    moment_size = columns * components
    if not reuse_moment:
        moment_size += (nodes - 1) * components
    node_stride = ceildiv(max(features * (components * 16 + 4), moment_size), 32) * 32
    panel = 16 if reuse_moment else 32
    projection = rows * (panel + 1) + panel * (columns + 1)
    if reuse_moment:
        # Read the moments in place and reuse the B tile to publish dP.
        parameters = max(rows * 16, columns * 16)
    else:
        parameters = columns * (rows + 1) + rows * 17 + columns * 16
    edges = 16 * (components * 16 + 4) + 16 * features
    shared = 4 * (nodes * node_stride + max(projection, parameters, edges))
    result = dict(nodes=nodes, rows=rows, q=columns, hstride=node_stride, shared=shared)
    if extra_bias:
        result["bias_offset"] = shared // 4
        result["shared"] += 4 * nodes * components * 16
    return result


def interleaved_dispatch(entries, tiles, consumer):
    # A path/pair/radial tile contributes to the same dP slice at each receiver.
    # Rotate its receiver order, then interleave tiles to spread both dP and
    # edge-gradient atomics across concurrent CTAs.
    paths = [(i, entry["nodes"], count)
             for i, (entry, count) in enumerate(zip(entries, tiles)) if count]
    tiles_by_height = {}
    for _, height, count in paths:
        tiles_by_height[height] = tiles_by_height.get(height, 0) + count
    # Taller groups finish their receiver rounds first.
    heights = sorted(tiles_by_height, reverse=True)
    lines = [f"    const int groups_{height} = (nodes + {height - 1}) / {height};"
             for height in heights]
    remaining = sum(tiles)
    if len(heights) == 1:
        lines += [f"    const int round = int(task) / {remaining};",
                  f"    int tile = int(task) % {remaining};"]
    else:
        lines += ["    int block = int(task), round, tile;", "    do {"]
        start = "0"
        for height in heights[:-1]:
            end = f"groups_{height}"
            lines += ["        {",
                      f"            const int span = ({end} - {start}) * {remaining};",
                      "            if (block < span) {",
                      f"                round = {start} + block / {remaining};",
                      f"                tile = block % {remaining};",
                      "                break;",
                      "            }",
                      "            block -= span;",
                      "        }"]
            remaining -= tiles_by_height[height]
            start = end
        lines += [f"        round = {start} + block / {remaining};",
                  f"        tile = block % {remaining};", "    } while (false);"]
    first_tile = 0
    for index, height, count in paths:
        groups = f"groups_{height}"
        condition = f"round < {groups}" if len(heights) > 1 else ""
        if condition:
            lines.append(f"    if ({condition}) {{")
        indent = "        " if condition else "    "
        lines += [f"{indent}if (tile < {count}) {{",
                  f"{indent}    const int group = (round + 7 * ({first_tile} + tile)) % {groups};",
                  f"{indent}    {consumer}<Path{index}>(in,out,rowptr,nodes,group,tile,scratch);",
                  f"{indent}    return;",
                  f"{indent}}}",
                  f"{indent}tile -= {count};"]
        if condition:
            lines.append("    }")
        first_tile += count
    return lines


def plan(op, radial, nodes, device, needs=(True,) * 4, *,
         interleave=False, with_bias=False, narrow_moments=False):
    sms = device.multi_processor_count
    features = min(16, 1 << max(0, (max(radial, 1) - 1).bit_length()))
    extra_bias = with_bias and radial % features == 0
    specs = weight_specs(op.meta)
    angular = max((spec["d3"] for spec in specs), default=0)
    order_small = 8 <= radial <= 16 and nodes >= 4 * sms and all(
        max(spec["d1"], spec["d2"], spec["d3"]) <= 3 for spec in specs
    )
    reuse_moment = (
        interleave and not with_bias and 8 <= radial <= 16 and nodes >= 4 * sms
        and needs == (True,) * 4 and specs and all(
            spec["edge_channels"] == 1 and 64 <= spec["out_channels"] <= 128
            and max(spec["d1"], spec["d2"], spec["d3"]) <= 7
            for spec in specs
        )
    )
    reuse_moment |= narrow_moments
    interleave = (
        interleave and 8 <= radial <= 32 and nodes >= 32 and needs == (True,) * 4
        and specs and (angular > 3 or order_small)
        and all(max(spec["d1"], spec["d2"], spec["d3"]) <= 7
                and spec["out_channels"] <= 32 for spec in specs)
    )
    interleave_radial = (radial > features and op.index_bits == 32 and nodes >= 4 * sms
                         and needs == (True,) * 4 and not with_bias)
    # Narrow paths leave more of a 32-column projection panel unused. Trade
    # receiver grouping for residency when at least a quarter is padding.
    # Large batches with deeper angular paths reuse more state in wider groups.
    compact = (
        interleave and angular > 3 and radial <= 16
        and (angular <= 5 or nodes < 8 * sms)
        and all(spec["edge_channels"] == 1 for spec in specs)
        and sum(spec["out_channels"] for spec in specs) <= 24 * len(specs)
    )
    limit = shared_memory_budget(device, 3 if compact else 2)
    entries = []
    row_capacity = 56 if reuse_moment else 32
    for spec in specs:
        count = min(max(nodes, 1), max(1, row_capacity // spec['d3']))
        while count > 1 and geometry(spec, features, count, extra_bias, reuse_moment)['shared'] > limit:
            count -= 1
        entry = geometry(spec, features, count, extra_bias, reuse_moment)
        if entry['shared'] > limit:
            return None
        entries.append(entry)

    def tasks():
        return sum(ceildiv(nodes, entry['nodes']) * ceildiv(radial, features)
                   * ceildiv(spec['in_channels'] * spec['edge_channels'], 16)
                   for spec, entry in zip(specs, entries))

    while tasks() < 2 * sms and any(entry['nodes'] > 1 for entry in entries):
        entries = [geometry(spec, features, max(1, entry['nodes'] // 2), extra_bias, reuse_moment)
                   for spec, entry in zip(specs, entries)]
    result = dict(kt=features, entries=entries, tasks=tasks(),
                  shared=max((entry["shared"] for entry in entries), default=0))
    if reuse_moment:
        result["reuse_moment"] = True
    if (interleave and 2 * sms <= result["tasks"] <= 8192
            or interleave_radial and 2 * sms <= result["tasks"] < 2**31):
        result["interleave"] = True
    return result


def emit_adjoint(spec, axis):
    dimension = spec['d1' if axis == 0 else 'd2']
    reduce_lanes = spec['edge_channels'] > 1 if axis == 0 else spec['edge_channels'] == 1
    name = 'grad_x' if axis == 0 else 'grad_y'
    lines = [f"    __device__ __forceinline__ static void {name}(const float* t, const float* x,"
             " float* out, bool live, bool active, int lp, int pair) {"]
    if not reduce_lanes:
        lines += ["        if (!live) return;"]
    t_components = {o for _, _, o, _ in spec['terms']}
    other_components = {term[1 - axis] for term in spec['terms']}
    condition = "live ? " if reduce_lanes else ""
    otherwise = " : 0.f" if reduce_lanes else ""
    lines += [f"        const float a{o} = {condition}t[{o} * Pairs]{otherwise};"
              for o in sorted(t_components)]
    lines += [f"        const float b{n} = {condition}__ldg(x + {n}){otherwise};"
              for n in sorted(other_components)]
    for part in range(dimension):
        lines += ["        {", "            float sum = 0.f;"]
        for term in spec['terms']:
            if term[axis] == part:
                _, _, o, c = term
                other = term[1 - axis]
                lines += [f"            sum = fmaf({float_literal(c)} * a{o}, b{other}, sum);"]
        if reduce_lanes and axis == 0:
            lines += [f"            const int key = pair / {spec['edge_channels']};",
                      "            #pragma unroll",
                      "            for (int delta = Pairs / 2; delta > 0; delta /= 2) {",
                      "                const float v = __shfl_down_sync(0xffffffffu, sum, delta, Pairs);",
                      "                const int next = __shfl_down_sync(0xffffffffu, key, delta, Pairs);",
                      "                if (lp + delta < Pairs && next == key) sum += v;",
                      "            }",
                      "            const int previous = __shfl_up_sync(0xffffffffu, key, 1, Pairs);",
                      f"            if (live && (lp == 0 || previous != key)) atomicAdd(out + {part}, sum);"]
        elif reduce_lanes:
            lines += ["            #pragma unroll",
                      "            for (int delta = Pairs / 2; delta > 0; delta /= 2)",
                      "                sum += __shfl_down_sync(0xffffffffu, sum, delta, Pairs);",
                      f"            if (active && lp == 0) atomicAdd(out + {part}, sum);"]
        else:
            lines += [f"            atomicAdd(out + {part}, sum);"]
        lines += ["        }"]
    return lines + ["    }"]


def reuse_angular_work(specs, radial):
    # A radial-major receiver tile repeats the angular contraction and input
    # adjoints. Keeping one edge tile live trades that work for another P*g
    # panel per edge tile.
    repeats = ceildiv(radial, 16) - 1
    if repeats <= 0 or radial % 8:
        return False
    angular = sum(s["in_channels"] * s["edge_channels"] * len(s["terms"])
                  for s in specs)
    projection = sum(s["in_channels"] * s["edge_channels"] * s["out_channels"] * s["d3"]
                     for s in specs)
    return 3 * repeats * angular * 16 >= 2 * radial * projection


def select_fp32_tile(specs, radial, *, short_projection=False):
    """Select a radial tile that can fill the FP32 projection microtiles."""
    if not specs or any(max(s['d1'], s['d2']) > 16 for s in specs):
        return None
    if reuse_angular_work(specs, radial):
        return 8

    panel = 16
    # Reusing a receiver panel pays off when the angular rows occupy more than
    # half a microtile and the pair/output tile has enough useful columns.
    rows = max(s['d3'] for s in specs)
    pairs = max(s['in_channels'] * s['edge_channels'] for s in specs)
    output = max(s['out_channels'] for s in specs)
    if rows <= panel // 2:
        return None
    if (radial >= PARAMETER_FEATURE_TILE or short_projection) and pairs >= panel:
        padded_output = ceildiv(output, panel) * panel
        if output > panel and 4 * output >= 3 * padded_output:
            return 8
    if (ceildiv(radial, panel) == 2 and min(pairs, output) >= panel // 2
            and max(pairs, output) <= panel):
        return 16
    return None

def plan_fp32(specs, kt, nodes, device, *, with_bias=False, edges=16, compact_pairs=False):
    panel = 32 if kt == 8 else 16
    max_pairs = max(spec["in_channels"] * spec["edge_channels"] for spec in specs)
    pairs = min(16, max(4, 1 << (max_pairs - 1).bit_length())) if compact_pairs else 16
    entries = []
    for spec in specs:
        d = spec['d3']
        rows = 1 << (d - 1).bit_length()
        gpitch = ceildiv(spec['out_channels'], panel) * panel + 1
        rs = d * pairs + 4
        phi = edges * (kt + int(kt == 16))
        panels = 16 if edges == 24 else panel
        work = max(panels * (kt * pairs + 1), kt * rs)
        shared = 4 * (ceildiv(rows * gpitch, 4) * 4 + 2 * edges * rs + phi + work)
        entry = dict(nodes=1, rows=rows, hstride=0, shared=shared)
        if with_bias:
            entry['bias_offset'] = shared // 4
            entry['shared'] += 8 * d * pairs
        entries.append(entry)
    edge_capacity = edges
    if compact_pairs and kt == 8:
        # Reserve four resident CTAs when using a wider edge tile.
        edge_words = [2 * (spec["d3"] * pairs + 4) + kt for spec in specs]
        budget = shared_memory_budget(device, 4)
        extra = min((budget - entry["shared"]) // (4 * words)
                    for entry, words in zip(entries, edge_words, strict=True))
        edge_capacity = min(32, edges + max(0, extra // 8 * 8))
        for entry, words in zip(entries, edge_words, strict=True):
            added = (edge_capacity - edges) * words
            if with_bias:
                entry["bias_offset"] += added
            entry["shared"] += 4 * added
    shared = max((entry['shared'] for entry in entries), default=0)
    if not shared or shared > shared_memory_budget(device, 2):
        return None
    tasks = nodes * sum(ceildiv(spec['in_channels'] * spec['edge_channels'], pairs) for spec in specs)
    return dict(kt=kt, entries=entries, tasks=tasks, shared=shared, reuse_radial=True, fp32=True,
                edges=edges, pairs=pairs, edge_capacity=edge_capacity if compact_pairs and kt == 8 else None)


def distribute_radial_tiles(schedule, radial, sms):
    # Increase parallelism only when receiver tasks leave the GPU underfilled.
    tasks, kt = schedule['tasks'], schedule['kt']
    if tasks >= sms:
        return
    tiles = ceildiv(radial, kt)
    tiles_per_cta = ceildiv(tiles, ceildiv(2 * sms, tasks))
    shards = ceildiv(tiles, tiles_per_cta)
    if shards > 1:
        schedule.update(radial_chunk=tiles_per_cta * kt, radial_shards=shards,
                        tasks=tasks * shards)


def receiver_edge_tile_input(with_bias):
    edge_adjoint = 'bias_adjoint[o * Pairs + lp]' if with_bias else '0.f'
    return (PACKED_BIAS_BEGIN if with_bias else '') + r'''    for (EdgeIndex eb = first; eb < last; eb += Edges) {
        for (int le = tid / Pairs; le < Edges; le += Threads / Pairs) {
            const EdgeIndex edge = eb + le;
            const bool live = edge < last && pair < Path::UV;
            if constexpr (NF || NP) {
                float value[D] = {};
                if (live) {
                    const int source = __ldg(in.src + edge);
                    const int64_t xb = int64_t(source) * XD + Path::XO + int64_t(pair / Path::V) * Path::D1;
                    const int64_t yb = int64_t(edge) * YD + Path::YO + int64_t(pair % Path::V) * Path::D2;
                    float x[Path::D1], y[Path::D2];
                    #pragma unroll
                    for (int i = 0; i < Path::D1; ++i) x[i] = __ldg(in.x + xb + i);
                    #pragma unroll
                    for (int j = 0; j < Path::D2; ++j) y[j] = __ldg(in.y + yb + j);
                    Path::angular(x, y, value);
                }
                #pragma unroll
                for (int o = 0; o < D; ++o) z[le * RS + o * Pairs + lp] = value[o];
            }
            if constexpr (NX || NY) {
                #pragma unroll
                for (int o = 0; o < D; ++o) t[le * RS + o * Pairs + lp] = ''' + edge_adjoint + r''';
            }
'''

def receiver_edge_tile_output(with_bias):
    return r'''        }

        if constexpr (NX || NY) {
            for (int le = tid / Pairs; le < Edges; le += Threads / Pairs) {
                const EdgeIndex edge = eb + le;
                const bool live = edge < last && pair < Path::UV;
                const int source = edge < last ? __ldg(in.src + edge) : 0;
                const int64_t xb = int64_t(source) * XD + Path::XO + int64_t(pair / Path::V) * Path::D1;
                const int64_t yb = int64_t(edge) * YD + Path::YO + int64_t(pair % Path::V) * Path::D2;
                if constexpr (NX)
                    Path::grad_x(t + le * RS + lp, in.y + (live ? yb : 0), out.x + (live ? xb : 0),
                                 live, edge < last, lp, pair);
                if constexpr (NY)
                    Path::grad_y(t + le * RS + lp, in.x + (live ? xb : 0), out.y + (live ? yb : 0),
                                 live, edge < last, lp, pair);
            }
        }
''' + (PACKED_BIAS_END if with_bias else '        __syncthreads();\n    }\n}\n')


PACKED_BIAS_BEGIN = r'''    // These moments live across all edge tiles of this receiver.
    float* bias_adjoint = memory + Path::BiasOffset;
    float* bias_moment = bias_adjoint + D * Pairs;
    __syncthreads();
    for (int at = tid; at < D * Pairs; at += Threads) {
        const int m = at / Pairs, p = pair_base + at % Pairs;
        float sum = 0.f;
        if (kb_start == 0 && p < Path::UV) {
            #pragma unroll 1
            for (int w = 0; w < Path::W; ++w)
                sum = fmaf(__ldg(in.bias + Path::PO + int64_t(p) * Path::W + w),
                           g[w * Path::MR + m], sum);
        }
        bias_adjoint[at] = sum;
        bias_moment[at] = 0.f;
    }
    __syncthreads();
'''


PACKED_BIAS_END = r'''        __syncthreads();
        const int rows = min(int64_t(Edges), int64_t(last) - eb);
        for (int at = tid; at < D * Pairs; at += Threads) {
            float sum = bias_moment[at];
            #pragma unroll 1
            for (int e = 0; e < rows; ++e)
                sum += z[e * RS + at];
            bias_moment[at] = sum;
        }
        __syncthreads();
    }
    for (int at = tid; kb_start == 0 && at < Pairs * Path::W; at += Threads) {
        const int p = at / Path::W, w = at % Path::W;
        if (pair_base + p < Path::UV) {
            float sum = 0.f;
            #pragma unroll
            for (int m = 0; m < D; ++m)
                sum = fmaf(bias_moment[m * Pairs + p], g[w * Path::MR + m], sum);
            atomicAdd(out.bias + Path::PO + int64_t(pair_base + p) * Path::W + w, sum);
        }
    }
}
'''


def wide_receiver_shared(specs, plan):
    edge_increase = 32 - 16
    return max(entry['shared'] + 4 * edge_increase * (2 * (s['d3'] * plan['pairs'] + 4) + plan['kt'])
               for entry, s in zip(plan['entries'], specs, strict=True))


PACKED_RECEIVER_TILE = r'''    constexpr int PairTiles = (Path::UV + Pairs - 1) / Pairs;
    const int pair_base = int(RadialChunk == K ? tile : tile % PairTiles) * Pairs;
    const int kb_start = RadialChunk == K ? 0 : int(tile / PairTiles) * RadialChunk;
    const int kb_end = min(K, kb_start + RadialChunk);
'''

def projection_setup_cuda(phi_pitch):
    return rf'''    float* panels = phi + Edges * {phi_pitch};
    static_assert(KT * RS <= PCapacity);
    using Project = Matrix<Path::MR, Q, 1, 4>;
    const bool async = Path::W % 4 == 0 && PD % 4 == 0 && Path::PO % 4 == 0
        && reinterpret_cast<uintptr_t>(in.p) % 16 == 0;
    if constexpr (DoubleBuffer && (NX || NY || NF))
        copy_panel<Path, Project>(panels, in, kb_start, 0, pair_base, async);
    int bank = 0;
'''

PADDED_EDGE_ADJOINTS = r'''            if constexpr (NX || NY) {
                using Adjoint = Matrix<Edges, 64, 2, 2>;
                const int e0 = Adjoint::row(), r0 = Adjoint::col();
                for (int rbase = 0; rbase < D * Pairs; rbase += 64) {
                    float sum[Adjoint::TM][Adjoint::TN];
                    const int r = rbase + r0;
                    #pragma unroll
                    for (int i = 0; i < Adjoint::TM; ++i) {
                        #pragma unroll
                        for (int j = 0; j < Adjoint::TN; ++j)
                            sum[i][j] = r + j < D * Pairs ? t[(e0 + i) * RS + r + j] : 0.f;
                    }
                    #pragma unroll
                    for (int k = 0; k < KT; ++k) {
                        float a[Adjoint::TM], b[Adjoint::TN];
                        #pragma unroll
                        for (int i = 0; i < Adjoint::TM; ++i)
                            a[i] = phi[(e0 + i) * (KT + 1) + k];
                        #pragma unroll
                        for (int j = 0; j < Adjoint::TN; ++j)
                            b[j] = r + j < D * Pairs ? work[k * RS + r + j] : 0.f;
                        #pragma unroll
                        for (int i = 0; i < Adjoint::TM; ++i) {
                            #pragma unroll
                            for (int j = 0; j < Adjoint::TN; ++j)
                                sum[i][j] = fmaf(a[i], b[j], sum[i][j]);
                        }
                    }
                    #pragma unroll
                    for (int i = 0; i < Adjoint::TM; ++i) {
                        #pragma unroll
                        for (int j = 0; j < Adjoint::TN; ++j)
                            if (r + j < D * Pairs)
                                t[(e0 + i) * RS + r + j] = sum[i][j];
                    }
                }
            }
            if constexpr (NF) {
                static_assert(Edges * KT == 2 * Threads, "two feature-gradient rows per thread");
                const int le = tid / KT, lk = tid % KT;
                const EdgeIndex edge = eb + le;
                constexpr int OtherEdge = Threads / KT;
                if (edge < last && kb + lk < K) {
                    float sums0[4] = {}, sums1[4] = {};
                    #pragma unroll 1
                    for (int o = 0; o < D; ++o) {
                        #pragma unroll
                        for (int p = 0; p < Pairs; p += 4) {
                            const int offset = o * Pairs + p;
                            const float4 b = *reinterpret_cast<const float4*>(work + lk * RS + offset);
                            const float4 a0 = *reinterpret_cast<const float4*>(z + le * RS + offset);
                            const float4 a1 = *reinterpret_cast<const float4*>(z + (le + OtherEdge) * RS + offset);
                            sums0[0] = fmaf(a0.x, b.x, sums0[0]);
                            sums0[1] = fmaf(a0.y, b.y, sums0[1]);
                            sums0[2] = fmaf(a0.z, b.z, sums0[2]);
                            sums0[3] = fmaf(a0.w, b.w, sums0[3]);
                            sums1[0] = fmaf(a1.x, b.x, sums1[0]);
                            sums1[1] = fmaf(a1.y, b.y, sums1[1]);
                            sums1[2] = fmaf(a1.z, b.z, sums1[2]);
                            sums1[3] = fmaf(a1.w, b.w, sums1[3]);
                        }
                    }
                    atomicAdd(out.phi + int64_t(edge) * K + kb + lk,
                              (sums0[0] + sums0[1]) + (sums0[2] + sums0[3]));
                    if (edge + OtherEdge < last)
                        atomicAdd(out.phi + int64_t(edge + OtherEdge) * K + kb + lk,
                                  (sums1[0] + sums1[1]) + (sums1[2] + sums1[3]));
                }
            }
            __syncthreads();
'''

EDGE_ADJOINTS = r'''            if constexpr (NX || NY) {
                for (int le = tid / Pairs; le < Edges; le += Threads / Pairs) {
                    if (eb + le < last && pair < Path::UV) {
                        #pragma unroll 1
                        for (int o = 0; o < D; ++o) {
                            float sum = t[le * RS + o * Pairs + lp];
                            #pragma unroll
                            for (int k = 0; k < KT; ++k)
                                sum = fmaf(phi[le * KT + k], work[k * RS + o * Pairs + lp], sum);
                            t[le * RS + o * Pairs + lp] = sum;
                        }
                    }
                }
            }
            if constexpr (NF) {
                for (int at = tid; at < Edges * KT; at += Threads) {
                    const int le = at / KT, lk = at % KT;
                    const EdgeIndex edge = eb + le;
                    if (edge >= last || kb + lk >= K) continue;
                    float sums[4] = {};
                    #pragma unroll 1
                    for (int o = 0; o < D; ++o) {
                        #pragma unroll
                        for (int p = 0; p < Pairs; p += 4) {
                            const float4 a = *reinterpret_cast<const float4*>(z + le * RS + o * Pairs + p);
                            const float4 b = *reinterpret_cast<const float4*>(work + lk * RS + o * Pairs + p);
                            sums[0] = fmaf(a.x, b.x, sums[0]);
                            sums[1] = fmaf(a.y, b.y, sums[1]);
                            sums[2] = fmaf(a.z, b.z, sums[2]);
                            sums[3] = fmaf(a.w, b.w, sums[3]);
                        }
                    }
                    atomicAdd(out.phi + int64_t(edge) * K + kb + lk, (sums[0]+sums[1])+(sums[2]+sums[3]));
                }
            }
            __syncthreads();
'''

SCALAR_PROJECTION_PANEL = r'''                for (int wb = 0; wb < Path::W; wb += 32) {
                    for (int at = tid; at < Q * 32; at += Threads) {
                        const int q = at / 32, w = wb + at % 32;
                        const int k = kb + q / Pairs, pair = pair_base + q % Pairs;
                        const int w0 = at % 32;
                        const int offset = Project::TN >= 4 ? w0 * Q + (q ^ w0) : w0 * (Q + 1) + q;
                        work[offset] = k < K && pair < Path::UV && w < Path::W
                            ? __ldg(in.p + int64_t(k) * PD + Path::PO + int64_t(pair) * Path::W + w)
                            : 0.f;
                    }
                    __syncthreads();
                    if constexpr (Project::TN % 4 == 0) {
                        const int m = Project::row(), q = Project::col();
                        #pragma unroll 1
                        for (int wb0 = 0; wb0 < 32; wb0 += 4) {
                            #pragma unroll
                            for (int r = 0; r < 4; ++r) {
                                float a[Project::TM], b[Project::TN];
                                #pragma unroll
                                for (int i = 0; i < Project::TM; ++i)
                                    a[i] = g[(m + i) * GPitch + wb + wb0 + r];
                                #pragma unroll
                                for (int j = 0; j < Project::TN; j += 4) {
                                    const float4 v = *reinterpret_cast<const float4*>(work + (wb0 + r) * Q + ((q + j) ^ wb0));
                                    const float values[] = {v.x, v.y, v.z, v.w};
                                    #pragma unroll
                                    for (int f = 0; f < 4; ++f) b[j + f] = values[f ^ r];
                                }
                                #pragma unroll
                                for (int i = 0; i < Project::TM; ++i) {
                                    #pragma unroll
                                    for (int j = 0; j < Project::TN; ++j)
                                        c[i][j] = fmaf(a[i], b[j], c[i][j]);
                                }
                            }
                        }
                    } else {
                        Project::template add<32>(c, g + wb, GPitch, work, Q + 1);
                    }
                    __syncthreads();
                }
'''


def packed_panel_cuda(tail_limit):
    return rf'''                const int m = Project::row(), q = Project::col();
                #pragma unroll 1
                for (int wb = 0; wb < Path::W; wb += PPanel) {{
                    if constexpr (!DoubleBuffer)
                        copy_panel<Path, Project>(panels, in, kb, wb, pair_base, async);
                    asm volatile("cp.async.wait_group 0;" ::: "memory");
                    __syncthreads();
                    const float* panel = panels + bank * PCapacity;
                    if constexpr (DoubleBuffer) {{
                        const bool more_w = wb + PPanel < Path::W;
                        const bool more_k = kb + KT < kb_end;
                        if (more_w || more_k || eb + Edges < last) {{
                            const int next_k = more_w ? kb : more_k ? kb + KT : kb_start;
                            const int next_w = more_w ? wb + PPanel : 0;
                            copy_panel<Path, Project>(panels + (bank ^ 1) * PCapacity,
                                in, next_k, next_w, pair_base, async);
                        }}
                    }}
                    #pragma unroll 1
                    for (int w = 0; w < PPanel{tail_limit}; w += 4) {{
                        float b[Project::TN][4];
                        #pragma unroll
                        for (int j = 0; j < Project::TN; ++j) {{
                            const float4 v = *reinterpret_cast<const float4*>(panel + p_slot<Project>(q + j, w));
                            b[j][0] = v.x; b[j][1] = v.y; b[j][2] = v.z; b[j][3] = v.w;
                        }}
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {{
                            float a[Project::TM];
                            load_receiver<Path, Project>(a, g, wb + w + r, m);
                            #pragma unroll
                            for (int i = 0; i < Project::TM; ++i) {{
                                #pragma unroll
                                for (int j = 0; j < Project::TN; ++j)
                                    c[i][j] = fmaf(a[i], b[j][r], c[i][j]);
                            }}
                        }}
                    }}
                    work = panels + bank * PCapacity;
                    if constexpr (DoubleBuffer)
                        bank ^= 1;
                    else
                        __syncthreads();
                }}
                if constexpr (DoubleBuffer)
                    __syncthreads();
                // The last projection tile is dead and can hold H.
'''


def packed_panel_copy_cuda(tail_skip):
    return rf'''
template<class Path, class Project>
__device__ __forceinline__ void load_receiver(float (&a)[Project::TM], const float* g, int w, int m) {{
    const float* src = g + w * Path::MR + m;
    if constexpr (Project::TM % 4 == 0) {{
        #pragma unroll
        for (int i = 0; i < Project::TM; i += 4) {{
            const float4 v = *reinterpret_cast<const float4*>(src + i);
            a[i] = v.x; a[i + 1] = v.y; a[i + 2] = v.z; a[i + 3] = v.w;
        }}
    }} else {{
        #pragma unroll
        for (int i = 0; i < Project::TM; ++i)
            a[i] = src[i];
    }}
}}

constexpr int PPanel = 16, PCapacity = Q * PPanel;

template<class Project>
__device__ __forceinline__ int p_slot(int q, int w) {{
    const int group = q / Project::TN;
    const int row = q ^ ((group >> 2) & 1);
    return row * PPanel + (w ^ ((group & 3) * 4));
}}

template<class Path, class Project>
__device__ __forceinline__ void copy_panel(float* buf, Inputs in, int kb, int wb, int pair_base, bool async) {{
    const int width = async ? 4 : 1;
    for (int at = threadIdx.x * width; at < PCapacity; at += Threads * width) {{
        const int q = at / PPanel, w = at % PPanel;
{tail_skip}        const int k = kb + q / Pairs, pair = pair_base + q % Pairs;
        const bool live = k < K && pair < Path::UV && wb + w < Path::W;
        const float* src = live
            ? in.p + int64_t(k) * PD + Path::PO + int64_t(pair) * Path::W + wb + w : in.p;
        const uint32_t dst = __cvta_generic_to_shared(buf + p_slot<Project>(q, w));
        if (async)
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                         :: "r"(dst), "l"(src), "r"(live ? 16 : 0));
        else
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
                         :: "r"(dst), "l"(src), "r"(live ? 4 : 0));
    }}
    asm volatile("cp.async.commit_group;" ::: "memory");
}}
'''


def make_fp32_consumer(kt, *, pipeline_projection=False, trim_w_tail=False,
                       with_bias=False, edge_tile=None):
    packed = pipeline_projection or kt == 16
    padded = kt == 16
    helpers = packed_panel_copy_cuda(
        "        if (wb + (w & ~3) >= Path::W) continue;\n" if trim_w_tail else ""
    ) if packed else ""
    panel = 16 if padded else 32
    projection_stride = f"    constexpr int GPitch = ((Path::W + {panel - 1}) / {panel}) * {panel} + 1;\n"
    phi_pitch = "(KT + 1)" if padded else "KT"
    phi_slot = "(at / KT) * (KT + 1) + at % KT" if padded else "at"
    tile_range = PACKED_RECEIVER_TILE if packed else "    const int pair_base = int(tile) * Pairs;\n"
    projection_setup = projection_setup_cuda(phi_pitch) if packed else f"    float* work = phi + Edges * {phi_pitch};\n"
    if packed:
        coordinates = "        const int m = at % Path::MR, w = at / Path::MR;\n"
        g_slot = "g[at]"
        first_column, last_column = "kb_start", "kb_end"
        work = "\n            float* work = panels;\n"
        alias = ""
        project = packed_panel_cuda(" && wb + w < Path::W" if trim_w_tail else "")
    else:
        coordinates = "        const int m = at / (GPitch - 1), w = at % (GPitch - 1);\n"
        g_slot = "g[m * GPitch + w]"
        first_column, last_column = "0", "K"
        work = ""
        alias = "                using Project = Matrix<Path::MR, Q, 1, 4>;\n"
        project = SCALAR_PROJECTION_PANEL + "                const int m = Project::row(), q = Project::col();\n"
    radial_loop = (
        r'''

        constexpr int RadialTiles = (K + KT - 1) / KT;
        const int start = NP ? int(node % RadialTiles) : 0;
        for (int itr = 0, ri = start; itr < RadialTiles; ++itr, ri = ri + 1 == RadialTiles ? 0 : ri + 1) {
            const int kb = ri * KT;
'''
        if padded else rf'''

        for (int kb = {first_column}; kb < {last_column}; kb += KT) {{
'''
    )
    adjoints = PADDED_EDGE_ADJOINTS if padded else EDGE_ADJOINTS
    edge_setup = ""
    if edge_tile is not None:
        min_edges, max_edges = edge_tile
        edge_setup = f"""    const EdgeIndex degree = last - first;
    const int Edges = degree > {max_edges} ? {max_edges} :
        max({min_edges}, int((degree + 7) / 8) * 8);
"""
    cuda = (helpers + r'''
template<class Path>
__device__ void consume_fp32_radial(Inputs in, Grads out, const EdgeIndex* rowptr,
                                    int64_t nodes, int64_t node, int64_t tile, float* memory) {
    if (node >= nodes) return;
    const EdgeIndex first = rowptr[node], last = rowptr[node + 1];
    if (first == last) return;
''' + edge_setup + r'''    constexpr int D = Path::D3, RS = D * Pairs + 4;
''' + projection_stride +
        r'''    const int tid = threadIdx.x, lp = tid % Pairs;
''' + tile_range + r'''    const int pair = pair_base + lp;
    float* g = memory;
    float* z = g + ((Path::MR * GPitch + 3) / 4) * 4;
    float* t = z + ((NF || NP) ? Edges * RS : 0);
    float* phi = t + ((NX || NY) ? Edges * RS : 0);
''' + projection_setup +
        rf'''    for (int at = tid; at < Path::MR * (GPitch - 1); at += Threads) {{
{coordinates}        {g_slot} = m < D && w < Path::W
            ? __ldg(in.g + node * GD + Path::GO + int64_t(w) * D + m) : 0.f;
    }}

''' + receiver_edge_tile_input(with_bias) +
        r'''        }''' + radial_loop + rf'''            if constexpr (NX || NY || NP) {{
                for (int at = tid; at < Edges * KT; at += Threads) {{
                    const EdgeIndex e = eb + at / KT;
                    const int k = kb + at % KT;
                    phi[{phi_slot}] = e < last && k < K ? __ldg(in.phi + int64_t(e) * K + k) : 0.f;
                }}
            }}
{work}            if constexpr (NX || NY || NF) {{
{alias}                float c[Project::TM][Project::TN] = {{}};
'''
        + project + r'''                #pragma unroll
                for (int i = 0; i < Project::TM; ++i) {
                    #pragma unroll
                    for (int j = 0; j < Project::TN; ++j) {
                        const int r = m + i, v = q + j;
                        if (r < D && v < Q)
                            work[(v / Pairs) * RS + r * Pairs + v % Pairs] = c[i][j];
                    }
                }
            }
            __syncthreads();
''' + adjoints +
        receiver_edge_tile_output(with_bias)
    )
    return cuda


def make_source(op, radial, needs, schedule, *, skip_padded=True, with_bias=False):
    structs, dispatch = [], []
    specs = weight_specs(op.meta)
    interleave = schedule.get("interleave", False)
    tile_counts = []
    reuse_radial = schedule.get('reuse_radial', False)
    use_fp32 = schedule.get('fp32', False)
    packed_bias = with_bias and use_fp32
    extra_bias = with_bias and not use_fp32 and radial % schedule['kt'] == 0
    tail_bias = with_bias and not (extra_bias or packed_bias)
    if use_fp32:
        consume_name = 'consume_fp32_radial'
        edge_tile = None
        if schedule.get("edge_capacity") is not None:
            edge_tile = (8, schedule["edge_capacity"])
        elif schedule.get("receiver_wide"):
            edge_tile = (16, 32)
        consumer = make_fp32_consumer(
            schedule["kt"], pipeline_projection=schedule.get("pipeline_projection", False),
            trim_w_tail=schedule.get("trim_w_tail", False), with_bias=packed_bias,
            edge_tile=edge_tile,
        )
    else:
        consume_name = 'consume'
        consumer = ''
    for index, (spec, entry) in enumerate(zip(specs, schedule['entries'])):
        lines = [f'struct Path{index} {{',
            f'    static constexpr int D1={spec["d1"]}, D2={spec["d2"]}, D3={spec["d3"]};',
            f'    static constexpr int U={spec["in_channels"]}, V={spec["edge_channels"]}, W={spec["out_channels"]}, UV=U*V;',
            f'    static constexpr int NT={entry["nodes"]}, MR={entry["rows"]}, HS={entry["hstride"]};',
            f'    static constexpr int64_t XO={spec["x_offset"]}ll, YO={spec["y_offset"]}ll, GO={spec["out_offset"]}ll, PO={spec["weight_offset"]}ll;',
            '    __device__ static void angular(const float* x, const float* y, float* z) {']
        if extra_bias or packed_bias:
            lines.insert(-1, f'    static constexpr int BiasOffset={entry["bias_offset"]};')
        lines += [f'        z[{o}]=0.f;' for o in range(spec['d3'])]
        lines += [f'        z[{o}]=fmaf({float_literal(c)}*x[{i}],y[{j}],z[{o}]);'
                  for i, j, o, c in spec['terms']]
        lines += ['    }', '    __device__ static void derivative(const float* t, const float* x, const float* y, float* a, float* b) {']
        lines += [f'        a[{i}]=0.f;' for i in range(spec['d1'])]
        lines += [f'        b[{j}]=0.f;' for j in range(spec['d2'])]
        for i, j, o, coefficient in spec['terms']:
            lines += [f'        if constexpr (NX) a[{i}]=fmaf({float_literal(coefficient)}*t[{o}],y[{j}],a[{i}]);',
                      f'        if constexpr (NY) b[{j}]=fmaf({float_literal(coefficient)}*t[{o}],x[{i}],b[{j}]);']
        lines += ['    }']
        if reuse_radial:
            if needs[0]:
                lines += emit_adjoint(spec, 0)
            if needs[1]:
                lines += emit_adjoint(spec, 1)
        lines += ['};']
        structs.append('\n'.join(lines))
        tiles = ceildiv(spec['in_channels'] * spec['edge_channels'], schedule.get("pairs", 16))
        if reuse_radial:
            tiles *= schedule.get('radial_shards', 1)
        else:
            tiles *= ceildiv(radial, schedule['kt'])
        tile_counts.append(tiles)
        if schedule.get("sharded"):
            dispatch += [
                f'    if (tile<{tiles}) {{',
                f'        if (group<(nodes+Path{index}::NT-1)/Path{index}::NT)',
                f'            consume<Path{index}>(in,out,rowptr,nodes,group,tile,scratch,order,split_nodes,split_shift);',
                '        return;',
                '    }',
                f'    tile-={tiles};',
            ]
        elif not interleave:
            dispatch += [f'    {{ const int64_t groups=(nodes+Path{index}::NT-1)/Path{index}::NT;',
                         f'      const int64_t count=groups*{tiles}ll;',
                         f'      if (task<count) {{ {consume_name}<Path{index}>(in,out,rowptr,nodes,task%groups,task/groups,scratch); return; }}',
                         '      task-=count; }']
    if interleave:
        dispatch = interleaved_dispatch(schedule["entries"], tile_counts, consume_name)
    config = '\n'.join([
        f'#define SKIP_PADDED {int(skip_padded)}',
        f'constexpr int K={radial}, KT={schedule["kt"]}, Pairs={schedule.get("pairs", 16)}, Q=KT*Pairs, Threads={128 if reuse_radial else 256}, Edges={schedule.get("edges", 16)};',
        f'constexpr int64_t XD={op.meta["in1_dim"]}ll, YD={op.meta["in2_dim"]}ll, GD={op.meta["out_dim"]}ll, PD={op.meta["weight_numel"]}ll;',
        f'constexpr int SharedBytes={schedule["shared"]};',
        'constexpr bool ' + ', '.join(f'{name}={str(bool(need)).lower()}'
                                     for name, need in zip(('NX', 'NY', 'NF', 'NP'), needs)) + ';'])
    if use_fp32 and (schedule['kt'] == 16 or schedule.get('pipeline_projection')):
        config += f'\nconstexpr int RadialChunk={schedule.get("radial_chunk", radial)};'
        config += f'\nconstexpr bool DoubleBuffer={str((schedule.get("edges", 16) == 16 and schedule["kt"] == 8)).lower()};'
    # Read the component-major receiver moments directly in the compact route.
    panel_loop = "        for(int wb=0;wb<Path::W;wb+=16) {\n"
    direct_moment = schedule.get("reuse_moment", False)
    moment_panel = panel_loop if direct_moment else panel_loop + MOMENT_PANEL
    paired_edges = direct_moment and schedule["kt"] > 8
    shards = None
    if schedule.get("sharded"):
        shards = sum(tile_counts), min(entry["nodes"] for entry in schedule["entries"])
    parameter_ctas = ""
    if schedule.get("parameter_ctas"):
        common, projection = parameter_source(
            op, radial, (False, False, False, True), tile=schedule.get("parameter_tile", 128),
            reuse_angular=True,
        )
        parameter_ctas = common + projection
    return fused_backward_cuda(
        config, '\n'.join(structs), '\n'.join(dispatch), moment_panel, consumer,
        direct_moment=direct_moment, reuse_radial=reuse_radial, paired_edges=paired_edges,
        with_bias=with_bias, tail_bias=tail_bias, extra_bias=extra_bias,
        parameter_ctas=parameter_ctas, stripe=bool(parameter_ctas and schedule.get("trim_w_tail")),
        shards=shards,
    )


def extra_bias_adjoint_cuda(grad_offset):
    return r'''
    const bool owns_bias = kb + KT == K;
    float* bias_state = memory + Path::BiasOffset;
    if (owns_bias) {
        const int lane = tid % 32;
        for (int at = tid / 32; at < count * D * 16; at += Threads / 32) {
            const int m = at / 16, pair = pair_base + at % 16;
            float value = 0.f;
            if (pair < Path::UV && lane < Path::W) {
                const float b = __ldg(in.bias + Path::PO + int64_t(pair) * Path::W + lane);
                const float g = __ldg(in.g + ''' + grad_offset + r''' + Path::GO + int64_t(lane)*D + m%D);
                value = b * g;
            }
            #pragma unroll
            for (int step = 16; step > 0; step /= 2)
                value += __shfl_down_sync(0xffffffffu, value, step);
            if (lane == 0) bias_state[at] = value;
        }
        __syncthreads();
    }'''


EXTRA_BIAS_GRADIENT = r'''
            if (owns_bias) {
                const int j = tid % 16, p = tid / 16;
                if (pair_base + p < Path::UV && j < width) {
                    float value = 0.f;
                    #pragma unroll 1
                    for (int r = 0; r < count * D; ++r)
                        value = fmaf(bias_state[r*16+p], b[r*17+j], value);
                    atomicAdd(out.bias + Path::PO + int64_t(pair_base+p)*Path::W + wb+j, value);
                }
            }'''


DIRECT_MOMENT_PRODUCT = r'''
    template<class Path>
    __device__ static void add_moments(float (&c)[TM][TN],const float* h,
                                       const float* b,int count) {
        static_assert(!Small && TN==2);
        constexpr int D=Path::D3;
        const int m=row(),n=col();
        h+=m;
        b+=n;
        #pragma unroll 1
        for (int receiver=0;receiver<count;++receiver) {
            #pragma unroll
            for (int o=0;o<D;++o) {
                static_assert(TM%4==0);
                float av[TM];
                #pragma unroll
                for (int i=0;i<TM;i+=4) {
                    const float4 v=*reinterpret_cast<const float4*>(h+o*Q+i);
                    av[i]=v.x;
                    av[i+1]=v.y;
                    av[i+2]=v.z;
                    av[i+3]=v.w;
                }
                const float2 bv=*reinterpret_cast<const float2*>(b+o*16);
                #pragma unroll
                for (int i=0;i<TM;++i) {
                    c[i][0]=fmaf(av[i],bv.x,c[i][0]);
                    c[i][1]=fmaf(av[i],bv.y,c[i][1]);
                }
            }
            h+=Path::HS;
            b+=D*16;
        }
    }
'''


def angular_adjoint_cuda(bias_t):
    return (
        r'''            float t[D]={};
            if constexpr(NX||NY) {
#if SKIP_PADDED
                if(live) {
'''
        rf'''#endif{bias_t}
'''
        r'''                    #pragma unroll
                    for(int k=0;k<KT;++k) {
                        const float f=phi[le*KT+k];
                        #pragma unroll
                        for(int o=0;o<D;++o) t[o]=fmaf(f,h[node_local*Path::HS+k*RS+o*16+lp],t[o]);
                    }
#if SKIP_PADDED
                }
#endif
            }
'''
    )


RADIAL_GRADIENT = r'''#if SKIP_PADDED
                if(lp<KT && edge<last) {
#else
                if(lp<KT) {
#endif
                    float q0=0.f,q1=0.f,q2=0.f,q3=0.f;
                    #pragma unroll 1
                    for(int p=0;p<16;p+=4) {
                        #pragma unroll
                        for(int o=0;o<D;++o) {
                            const float4 a=*reinterpret_cast<const float4*>(z+le*RS+o*16+p);
                            const float4 b=*reinterpret_cast<const float4*>(h+node_local*Path::HS+lp*RS+o*16+p);
                            q0=fmaf(a.x,b.x,q0);q1=fmaf(a.y,b.y,q1);
                            q2=fmaf(a.z,b.z,q2);q3=fmaf(a.w,b.w,q3);
                        }
                    }
                    if(edge<last && kb+lp<K) atomicAdd(out.phi+int64_t(edge)*K+kb+lp,(q0+q1)+(q2+q3));
                }
'''


PAIRED_RADIAL_GRADIENT = r'''                if (lp < KT && le < Edges / 2 && edge < last) {
                    float first[4]{}, second[4]{};
                    const EdgeIndex next = edge + Edges / 2;
                    #pragma unroll 1
                    for (int p = 0; p < 16; p += 4) {
                        #pragma unroll
                        for (int o = 0; o < D; ++o) {
                            const float4 weight = *reinterpret_cast<const float4*>(
                                h + node_local * Path::HS + lp * RS + o * 16 + p);
                            const float4 a = *reinterpret_cast<const float4*>(z + le * RS + o * 16 + p);
                            const float4 b = *reinterpret_cast<const float4*>(z + (le + Edges / 2) * RS + o * 16 + p);
                            first[0] = fmaf(a.x, weight.x, first[0]);
                            first[1] = fmaf(a.y, weight.y, first[1]);
                            first[2] = fmaf(a.z, weight.z, first[2]);
                            first[3] = fmaf(a.w, weight.w, first[3]);
                            second[0] = fmaf(b.x, weight.x, second[0]);
                            second[1] = fmaf(b.y, weight.y, second[1]);
                            second[2] = fmaf(b.z, weight.z, second[2]);
                            second[3] = fmaf(b.w, weight.w, second[3]);
                        }
                    }
                    if (kb + lp < K) {
                        atomicAdd(out.phi + int64_t(edge) * K + kb + lp,
                                  (first[0] + first[1]) + (first[2] + first[3]));
                        if (next < last)
                            atomicAdd(out.phi + int64_t(next) * K + kb + lp,
                                      (second[0] + second[1]) + (second[2] + second[3]));
                    }
                }
'''


MOMENT_PANEL = """\
            for(int at=tid;at<Q*MR;at+=Threads) {
                const int q=at/MR,r=at%MR,n=r/D,o=r%D;
                a[q*(MR+1)+r]=r<count*D?h[n*Path::HS+n*D+q*D+o]:0.f;
            }
"""


PARAMETER_CTA = r'''    if (task >= feature_tasks) {
        const int64_t projection_task = task - feature_tasks;
        const int panel = projection_task % parameter_ctas::kPanels;
        const int split = (projection_task / parameter_ctas::kPanels) % splits;
        const int feature = projection_task / (int64_t(parameter_ctas::kPanels) * splits);
        const parameter_ctas::Inputs parameter{
            in.x,in.y,in.phi,in.p,in.g,in.src,in.dst,nullptr};
        auto& tile = *reinterpret_cast<parameter_ctas::ProjectionTile*>(scratch);
        parameter_ctas::projection_tile_backward(
            tile, parameter, out.p, nullptr, edges, panel, splits, split, feature * parameter_ctas::kFeatureTile);
        return;
    }
'''


SHARD_ROW_STORAGE = r'''struct GradientRow { int node; EdgeIndex first, last; };
static_assert(sizeof(GradientRow) == 3*sizeof(float));
template<class Path>
__device__ GradientRow& row_slot(float* memory,int local) {
    // H leaves four floats at the end of its final K slice. The moment
    // epilogue packs from the front and also leaves this row-record slot.
    static_assert(Path::HS >= Q*Path::D3+(Path::NT-1)*Path::D3+3);
    return *reinterpret_cast<GradientRow*>(memory+(local+1)*Path::HS-3);
}
'''


def fused_backward_cuda(
    config, paths, dispatch, moment_panel, consumer, *,
    direct_moment, reuse_radial, paired_edges, with_bias, tail_bias, extra_bias,
    parameter_ctas, stripe, shards,
):
    moment_storage = "o*Q+tid" if direct_moment else "node_local*D+tid*D+o"
    projection_width = 16 if direct_moment else 32
    projection_pitch = 17 if direct_moment else 33
    moment_product = DIRECT_MOMENT_PRODUCT if direct_moment else ""
    moment_stride = 16 if direct_moment else 17
    if direct_moment:
        moment_contract = "Gemm::template add_moments<Path>(values,h,b,count)"
        moment_buffers = "float* b=work;float* c=work;"
    else:
        moment_contract = "Gemm::template add<MR>(values,a,MR+1,b,17)"
        moment_buffers = "float* a=work;float* b=a+Q*(MR+1);float* c=b+MR*17;"
    radial_consumer = consumer + '\n' if reuse_radial else consumer
    launch_bounds = '128,2' if reuse_radial else '256'
    threads = 'Threads' if reuse_radial else '256'
    properties_decl = '' if reuse_radial else 'cudaDeviceProp p;'
    properties_fetch = '' if reuse_radial else '    C10_CUDA_CHECK(cudaGetDeviceProperties(&p,device));\n'
    resident = 'blocks>=2' if reuse_radial else 'blocks*256*4>=p.maxThreadsPerMultiProcessor'
    bias_inputs = ' const float* bias;' if with_bias else ''
    bias_outputs = ' float* bias;' if with_bias else ''
    load_projection = ('k<=K && pair<Path::UV && w<Path::W\n'
            '                    ?__ldg((k==K?in.bias:in.p+int64_t(k)*PD)+Path::PO+int64_t(pair)*Path::W+w):0.f'
            if tail_bias else
            'k<K && pair<Path::UV && w<Path::W\n'
            '                    ?__ldg(in.p+int64_t(k)*PD+Path::PO+int64_t(pair)*Path::W+w):0.f')
    load_radial = ('e<last && k<K?__ldg(in.phi+int64_t(e)*K+k):float(e<last && k==K)'
            if tail_bias else 'e<last && k<K?__ldg(in.phi+int64_t(e)*K+k):0.f')
    projection_limit = 'k<=K' if tail_bias else 'k<K'
    projection_gradient = '(k==K?out.bias:out.p+int64_t(k)*PD)' if tail_bias else 'out.p+int64_t(k)*PD'
    zero_bias = '\n        if(i<PD)out.bias[i]=0.f;' if with_bias else ''
    bias_args = ', const torch::Tensor& bias, const torch::Tensor& db' if with_bias else ''
    out_bias = ',db.data_ptr<float>()' if with_bias else ''
    in_bias = ',bias.data_ptr<float>()' if with_bias else ''
    grad_node = "row_slot<Path>(memory,m/D).node*GD" if shards else "(node_start+m/D)*GD"
    moment_node = "row_slot<Path>(memory,r/D).node*GD" if shards else "(node_start+r/D)*GD"
    extra_adjoint = extra_bias_adjoint_cuda(grad_node) if extra_bias else ''
    bias_local = '\n        float bias_sums[D]={};' if extra_bias else ''
    bias_t = (r'''
                    if (owns_bias) {
                        #pragma unroll
                        for (int o=0; o<D; ++o) t[o]=bias_state[(node_local*D+o)*16+lp];
                    }''' if extra_bias else '')
    bias_reduce = (r'''
                        if (owns_bias && k==0) {
                            #pragma unroll
                            for (int o=0; o<D; ++o) bias_sums[o]+=z[e*RS+o*16+p];
                        }''' if extra_bias else '')
    bias_store = (r'''
        if (owns_bias && tid<16) {
            #pragma unroll
            for (int o=0; o<D; ++o) bias_state[(node_local*D+o)*16+lp]=bias_sums[o];
        }''' if extra_bias else '')
    extra_gradient = EXTRA_BIAS_GRADIENT if extra_bias else ''

    edge_radial_gradient = PAIRED_RADIAL_GRADIENT if paired_edges else RADIAL_GRADIENT
    adjoint = angular_adjoint_cuda(bias_t)
    edge_adjoint_early = "" if paired_edges else adjoint
    edge_adjoint_late = adjoint if paired_edges else ""
    extra_headers = declarations = input_fields = tensor_args = run_args = kernel_args = ""
    launch_tail = "rowptr.data_ptr<EdgeIndex>(),x.size(0)"
    setup = "    if(tasks) {\n"
    task_index = "    int64_t task=blockIdx.x;\n"
    grid = "tasks"
    shared_bytes = "SharedBytes"
    shard_args = ""
    source_rows = r'''    const int64_t node_start=group*Path::NT;
    const int count=nodes-node_start<Path::NT?int(nodes-node_start):Path::NT;
    if(count<=0 || rowptr[node_start]==rowptr[node_start+count]) return;
'''
    edge_row = r'''        const int64_t node=node_start+node_local;
        const EdgeIndex first=rowptr[node],last=rowptr[node+1];
'''
    launch_prefix = ""
    if shards:
        tiles, min_group = shards
        declarations = RECEIVER_ROWS + f"\nconstexpr int PathTiles={tiles}, MinGroup={min_group};\n" + SHARD_ROW_STORAGE
        shard_args = ",\n                       const int32_t* order, int64_t split_nodes, int split_shift"
        kernel_args = ",const int32_t* order,int64_t split_nodes,int split_shift"
        run_args = ",const at::Tensor& order,int64_t split_nodes,int split_shift"
        source_rows = r'''    const int64_t groups=(nodes+Path::NT-1)/Path::NT;
    const int count=int(1+(nodes-1-group)/groups);
    const int64_t real_nodes=nodes-split_nodes*((int64_t(1)<<split_shift)-1);
    bool has_edges=false;
    if(tid<count) {
        const auto row=receiver_row(rowptr,order,group+groups*tid,real_nodes,split_nodes,split_shift);
        row_slot<Path>(memory,tid)={int(row.node),row.first,row.last};
        has_edges=row.first<row.last;
    }
    if(!__syncthreads_or(has_edges)) return;
'''
        edge_row = r'''        const auto row=row_slot<Path>(memory,node_local);
        const EdgeIndex first=row.first,last=row.last;
'''
        task_index = r'''    const int64_t group=int64_t(blockIdx.x)/PathTiles;
    int64_t tile=int64_t(blockIdx.x)%PathTiles;
'''
        launch_prefix = r'''        const int64_t rows=x.size(0)+split_nodes*((int64_t(1)<<split_shift)-1);
        const int64_t groups=(rows+MinGroup-1)/MinGroup;
'''
        grid = "groups*PathTiles"
        launch_tail = "\n            in,out,rowptr.data_ptr<EdgeIndex>(),rows,order.data_ptr<int32_t>(),split_nodes,split_shift"
    if parameter_ctas:
        extra_headers = CUDA_HEADERS.strip() + "\n"
        declarations = ("namespace parameter_ctas {\n\n\n" + parameter_ctas + "\n}\n" + r'''
constexpr int KernelSharedBytes = SharedBytes > sizeof(parameter_ctas::ProjectionTile)
    ? SharedBytes : sizeof(parameter_ctas::ProjectionTile);
''')
        input_fields = " const int32_t* dst;"
        tensor_args = "const torch::Tensor& dst,"
        in_bias += ",dst.data_ptr<int32_t>()"
        run_args = ",int splits"
        kernel_args = ", int64_t feature_tasks, EdgeIndex edges, int splits"
        shared_bytes = "KernelSharedBytes"
        grid = "tasks+parameter_tasks"
        setup = r'''    const EdgeIndex edges = y.size(0);
    const int64_t parameter_tasks = edges ? int64_t(parameter_ctas::kPanels) * splits
        * parameter_ctas::kFeatureBlocks : 0;
'''
        launch_tail += ",tasks,edges,splits"
        if stripe:
            kernel_args += ", int64_t groups"
            setup += r'''    const int64_t feature_groups = tasks / 192;
    const int64_t parameter_groups = parameter_tasks / 64;
    const int64_t groups = feature_groups < parameter_groups ? feature_groups : parameter_groups;
'''
            launch_tail += ",groups"
            task_index = r'''    constexpr int feature_group = 192;
    constexpr int parameter_group = 64;
    constexpr int group_size = feature_group + parameter_group;
    const uint32_t block = blockIdx.x;
    int64_t task = block;
    if (block < groups * group_size) {
        const uint32_t group = block / group_size;
        const int lane = int(block - group * group_size);
        task = lane < feature_group ? group * feature_group + lane
            : feature_tasks + group * parameter_group + (lane - feature_group);
    } else if (block < feature_tasks + groups * parameter_group) {
        // The remaining feature tasks precede the remaining parameter tasks.
        task -= groups * parameter_group;
    }
'''
        setup += "    if (tasks + parameter_tasks) {\n"
        task_index += PARAMETER_CTA
    launch_inputs = launch_tail if shards else "in,out," + launch_tail

    return (
        extra_headers + r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <optional>
#include <pybind11/stl.h>
namespace {
'''
        rf'''{config}
{declarations}struct Inputs {{ const float *x,*y,*phi,*p,*g; const int32_t* src;{bias_inputs}{input_fields} }};
struct Grads {{ float *x,*y,*phi,*p;{bias_outputs} }};
{paths}
'''
        r'''
template<int M,int N,int RW,int CW>
struct Matrix {
    static constexpr bool Small=M*N<Threads;
    static constexpr int WM=M/RW, WN=N/CW;
    static constexpr int LR=Small?1:(WM < 32/(WN<8?WN:8) ? WM : 32/(WN<8?WN:8));
    static constexpr int LC=Small?1:32/LR;
    static constexpr int TM=Small?1:WM/LR, TN=Small?1:WN/LC;
    __device__ static int row() { return Small?int(threadIdx.x)/N:int(threadIdx.x/32)/CW*WM+int((threadIdx.x%32)/LC)*TM; }
    __device__ static int col() { return Small?int(threadIdx.x)%N:int(threadIdx.x/32)%CW*WN+int(threadIdx.x%LC)*TN; }
    template<int R>
    __device__ static void add(float (&c)[TM][TN],const float* a,int ap,const float* b,int bp) {
        const int m=row(),n=col();
        if constexpr (Small) {
            if (m<M && n<N) {
                #pragma unroll 1
                for(int r=0;r<R;++r) c[0][0]=fmaf(a[m*ap+r],b[r*bp+n],c[0][0]);
            }
        } else {
            #pragma unroll 1
            for(int r=0;r<R;++r) {
                float av[TM],bv[TN];
                #pragma unroll
                for(int i=0;i<TM;++i) av[i]=a[(m+i)*ap+r];
                #pragma unroll
                for(int j=0;j<TN;++j) bv[j]=b[r*bp+n+j];
                #pragma unroll
                for(int i=0;i<TM;++i) {
                    #pragma unroll
                    for(int j=0;j<TN;++j) c[i][j]=fmaf(av[i],bv[j],c[i][j]);
                }
            }
        }
    }
'''
        rf'''{moment_product}}};
'''
        r'''
__device__ __forceinline__ int c_offset(int row,int col,int step) {
    return (row*16+col)^((row/step)&1)^(((row/(2*step))&1)<<4);
}

template<class Path>
__device__ void consume(Inputs in,Grads out,const EdgeIndex* rowptr,int64_t nodes,
                       int64_t group,int64_t tile,float* memory'''
        rf'''{shard_args}) {{
'''
        r'''    constexpr int D=Path::D3, RS=D*16+4, MR=Path::MR;
    const int tid=threadIdx.x,lp=tid%16,le=tid/16;
    const int pair_base=int(tile%((Path::UV+15)/16))*16;
    const int kb=int(tile/((Path::UV+15)/16))*KT;
'''
        rf'''{source_rows}    float* h=memory;
'''
        rf'''    float* work=h+Path::NT*Path::HS;{extra_adjoint}
'''
        r'''    if constexpr(NX||NY||NF) {
        using Gemm=Matrix<MR,Q,1,8>;
        float c[Gemm::TM][Gemm::TN]={};
'''
        rf'''        float* a=work; float* b=a+MR*{projection_pitch};
        for(int wb=0;wb<Path::W;wb+={projection_width}) {{
            for(int at=tid;at<MR*{projection_width};at+=Threads) {{
                const int m=at/{projection_width},w=wb+at%{projection_width};
                a[m*{projection_pitch}+at%{projection_width}]=m<count*D && w<Path::W
                    ?__ldg(in.g+{grad_node}+Path::GO+int64_t(w)*D+m%D):0.f;
            }}
            for(int at=tid;at<Q*{projection_width};at+=Threads) {{
                const int q=at/{projection_width},w=wb+at%{projection_width},k=kb+q/16,pair=pair_base+q%16;
                b[(at%{projection_width})*(Q+1)+q]={load_projection};
            }}
            __syncthreads();
            Gemm::template add<{projection_width}>(c,a,{projection_pitch},b,Q+1);
'''
        r'''            __syncthreads();
        }
        const int m=Gemm::row(),q=Gemm::col();
        #pragma unroll
        for(int i=0;i<Gemm::TM;++i) {
            #pragma unroll
            for(int j=0;j<Gemm::TN;++j) {
                const int r=m+i,v=q+j;
                if(r<count*D && v<Q)
                    h[(r/D)*Path::HS+(v/16)*RS+(r%D)*16+v%16]=c[i][j];
            }
        }
        __syncthreads();
    }
    float* z=work;
    float* phi=z+Edges*RS;
    for(int node_local=0;node_local<count;++node_local) {
'''
        rf'''{edge_row}        float sums[D]={{}};{bias_local}
'''
        r'''        for(EdgeIndex eb=first;eb<last;eb+=Edges) {
            const EdgeIndex edge=eb+le;
            const int pair=pair_base+lp;
            const bool live=edge<last && pair<Path::UV;
            const int source=edge<last?__ldg(in.src+edge):0;
            const int64_t xb=int64_t(source)*XD+Path::XO+int64_t(pair/Path::V)*Path::D1;
            const int64_t yb=int64_t(edge)*YD+Path::YO+int64_t(pair%Path::V)*Path::D2;
            float x[Path::D1]={},y[Path::D2]={};
            if(live) {
                if constexpr(NY||NF||NP) {
                    #pragma unroll
                    for(int i=0;i<Path::D1;++i) x[i]=__ldg(in.x+xb+i);
                }
                if constexpr(NX||NF||NP) {
                    #pragma unroll
                    for(int j=0;j<Path::D2;++j) y[j]=__ldg(in.y+yb+j);
                }
            }
            if constexpr(NF||NP) {
                float value[D]={};
                if(live) Path::angular(x,y,value);
                #pragma unroll
                for(int o=0;o<D;++o) z[le*RS+o*16+lp]=value[o];
            }
            if constexpr(NX||NY||NP) {
                for(int at=tid;at<Edges*KT;at+=Threads) {
                    const EdgeIndex e=eb+at/KT;const int k=kb+at%KT;
'''
        rf'''                    phi[at]={load_radial};
'''
        r'''                }
            }
            __syncthreads();
'''
        rf'''{edge_adjoint_early}            if constexpr(NF) {{
'''
        rf'''{edge_radial_gradient}            }}
'''
        r'''            if constexpr(NP) {
                if(tid<Q) {
                    const int k=tid/16,p=tid%16;
                    const int active=last-eb<Edges?int(last-eb):Edges;
                    #pragma unroll 1
                    for(int e=0;e<active;++e) {
                        const float f=phi[e*KT+k];
                        #pragma unroll
'''
        rf'''                        for(int o=0;o<D;++o) sums[o]=fmaf(f,z[e*RS+o*16+p],sums[o]);{bias_reduce}
'''
        r'''                    }
                }
            }
'''
        rf'''{edge_adjoint_late}            if constexpr(NX||NY) {{
'''
        r'''                float a[Path::D1]={},b[Path::D2]={};
#if SKIP_PADDED
                if(live)
#endif
                Path::derivative(t,x,y,a,b);
                if constexpr(NX) {
                    #pragma unroll
                    for(int i=0;i<Path::D1;++i) {
                        float value=a[i];
                        if constexpr(Path::V>1) {
                            const int key=pair/Path::V;
                            #pragma unroll
                            for(int delta=8;delta>0;delta/=2) {
                                const float other=__shfl_down_sync(0xffffffffu,value,delta,16);
                                const int next=__shfl_down_sync(0xffffffffu,key,delta,16);
                                if(lp+delta<16 && next==key) value+=other;
                            }
                            const int previous=__shfl_up_sync(0xffffffffu,key,1,16);
                            if(live && (lp==0||previous!=key)) atomicAdd(out.x+xb+i,value);
                        } else if(live) atomicAdd(out.x+xb+i,value);
                    }
                }
                if constexpr(NY) {
                    #pragma unroll
                    for(int j=0;j<Path::D2;++j) {
                        float value=b[j];
                        if constexpr(Path::V==1) {
                            #pragma unroll
                            for(int delta=8;delta>0;delta/=2) value+=__shfl_down_sync(0xffffffffu,value,delta,16);
                            if(edge<last && lp==0) atomicAdd(out.y+yb+j,value);
                        } else if(live) atomicAdd(out.y+yb+j,value);
                    }
                }
            }
            __syncthreads();
        }
        if constexpr(NP) {
            if(tid<Q) {
                #pragma unroll
'''
        rf'''                for(int o=0;o<D;++o) h[node_local*Path::HS+{moment_storage}]=sums[o];
            }}
        }}{bias_store}
'''
        r'''    }
    __syncthreads();
    if constexpr(NP) {
        using Gemm=Matrix<Q,16,8,1>;
'''
        rf'''        {moment_buffers}
{moment_panel}            for(int at=tid;at<MR*16;at+=Threads) {{
                const int r=at/16,w=wb+at%16;
                b[r*{moment_stride}+at%16]=r<count*D && w<Path::W
'''
        rf'''                    ?__ldg(in.g+{moment_node}+Path::GO+int64_t(w)*D+r%D):0.f;
            }}
            __syncthreads();
            float values[Gemm::TM][Gemm::TN]={{}};
'''
        rf'''            {moment_contract};
'''
        r'''            __syncthreads();
            const int q=Gemm::row(),w=Gemm::col();
            #pragma unroll
            for(int i=0;i<Gemm::TM;++i) {
                #pragma unroll
                for(int j=0;j<Gemm::TN;++j) c[c_offset(q+i,w+j,Gemm::TM)]=values[i][j];
            }
            __syncthreads();
            const int width=Path::W-wb<16?Path::W-wb:16;
            for(int at=tid;at<Q*width;at+=Threads) {
                const int r=at/width,col=at%width,k=kb+r/16,pair=pair_base+r%16;
'''
        rf'''                if({projection_limit} && pair<Path::UV)
                    atomicAdd({projection_gradient}+Path::PO+int64_t(pair)*Path::W+wb+col,c[c_offset(r,col,Gemm::TM)]);
            }}{extra_gradient}
'''
        r'''            __syncthreads();
        }
    }
}

'''
        rf'''{radial_consumer}__global__ __launch_bounds__({launch_bounds}) void all_fused_backward(Inputs in,Grads out,const EdgeIndex* rowptr,int64_t nodes{kernel_args}) {{
    extern __shared__ __align__(16) float scratch[];
{task_index}'''
        f"{dispatch}\n"
        r'''}
__global__ void zero_outputs(Grads out,int64_t nx,int64_t ny,int64_t nf,int64_t np) {
    const int64_t largest=max(max(nx,ny),max(nf,np));
    for(int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<largest;i+=int64_t(gridDim.x)*blockDim.x) {
'''
        rf'''        if(i<nx)out.x[i]=0.f;if(i<ny)out.y[i]=0.f;if(i<nf)out.phi[i]=0.f;if(i<np)out.p[i]=0.f;{zero_bias}
'''
        r'''    }
}
}
void configure(int device) {
    const c10::cuda::CUDAGuard guard(device);
'''
        rf'''    C10_CUDA_CHECK(cudaFuncSetAttribute(all_fused_backward,cudaFuncAttributeMaxDynamicSharedMemorySize,{shared_bytes}));
'''
        r'''    C10_CUDA_CHECK(cudaFuncSetAttribute(zero_outputs,cudaFuncAttributeMaxDynamicSharedMemorySize,0));
}
int resource_fit(int device) {
    const c10::cuda::CUDAGuard guard(device);
'''
        rf'''    {properties_decl}cudaFuncAttributes a;int blocks=0;
{properties_fetch}    C10_CUDA_CHECK(cudaFuncGetAttributes(&a,all_fused_backward));
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,all_fused_backward,{threads},{shared_bytes}));
    return {resident} && a.localSizeBytes==0;
'''
        r'''}
using OptionalTensor=std::optional<torch::Tensor>;
void run(const torch::Tensor& x,const torch::Tensor& y,const torch::Tensor& phi,const torch::Tensor& p,const torch::Tensor& g,
'''
        rf'''         const torch::Tensor& src,{tensor_args}const torch::Tensor& rowptr,const OptionalTensor& dx,const OptionalTensor& dy,
         const OptionalTensor& df,const OptionalTensor& dp,int64_t tasks,int blocks{run_args}{bias_args}) {{
'''
        r'''    const c10::cuda::CUDAGuard guard(x.device());
    const auto stream=at::cuda::getCurrentCUDAStream(x.get_device());
    Grads out{dx?dx->data_ptr<float>():nullptr,dy?dy->data_ptr<float>():nullptr,
'''
        rf'''              df?df->data_ptr<float>():nullptr,dp?dp->data_ptr<float>():nullptr{out_bias}}};
'''
        r'''    const int64_t nx=dx?dx->numel():0,ny=dy?dy->numel():0,nf=df?df->numel():0,np=dp?dp->numel():0;
    zero_outputs<<<blocks,256,0,stream>>>(out,nx,ny,nf,np);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
'''
        rf'''{setup}        Inputs in{{x.data_ptr<float>(),y.data_ptr<float>(),phi.data_ptr<float>(),p.data_ptr<float>(),g.data_ptr<float>(),src.data_ptr<int32_t>(){in_bias}}};
{launch_prefix}        all_fused_backward<<<dim3({grid}),{threads},{shared_bytes},stream>>>({launch_inputs});
'''
        r'''        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) { m.def("configure",&configure);m.def("resource_fit",&resource_fit);m.def("run",&run); }
'''
    )


def load_kernel(op, radial, needs, schedule, device, arch, *,
                skip_padded=True, compact_native=False, with_bias=False):
    cache = getattr(op, '_weight_backward_extensions', None)
    if cache is None:
        cache = op._weight_backward_extensions = {}
    # Tasks only affect the grid size. The tile layout determines the CUDA.
    layout = tuple(sorted((name, value) for name, value in schedule.items()
                          if name not in ('entries', 'tasks')))
    entries = tuple(tuple(sorted(entry.items())) for entry in schedule['entries'])
    key = (radial, needs, device, arch, op.index_bits, skip_padded, compact_native,
           with_bias, layout, entries)
    if key not in cache:
        cache[key] = compile_kernel(
            op, radial, needs, schedule, device, arch,
            skip_padded=skip_padded, compact_native=compact_native, with_bias=with_bias,
        )
    return cache[key]


def compile_kernel(op, radial, needs, schedule, device, arch, *,
                   skip_padded, compact_native, with_bias):
    source = make_source(op, radial, needs, schedule, skip_padded=skip_padded, with_bias=with_bias)
    name = 'lunatp_uvwconv_weight_backward_fused'
    if schedule.get('receiver_wide', False):
        name = 'lunatp_uvwconv_weight_backward_wide_receiver_ieee_fp32'
        if schedule['parameter_tile'] > PARAMETER_FEATURE_TILE:
            name += '_paired_radial'
    if schedule.get("trim_w_tail") and schedule.get("parameter_ctas"):
        name = 'lunatp_uvwconv_weight_backward_stripe_192'
    if schedule.get("sharded"):
        name += "_sharded"
    if with_bias:
        name = name + '_affine' if schedule.get('fp32') else 'lunatp_uvwconv_weight_affine_backward'
    kernel = load_cuda_extension(
        name, source, arch=arch,
        use_fast_math=False, index_bits=op.index_bits, minimal_headers=True,
        compact_native=compact_native,
    )
    kernel.configure(device)
    return kernel if kernel.resource_fit(device) else None


@lru_cache(maxsize=128)
def projection_width(op):
    return max((spec["out_channels"] for spec in op.meta["generated_specs"]), default=0)


def use_narrow_edge_adjoint(op, radial, edges, device):
    columns = projection_width(op)
    if radial <= PARAMETER_FEATURE_TILE // 2 or not edges or not columns:
        return False
    properties = get_device_properties(device)
    # Edge tiles avoid scheduling repeated receiver reductions for a narrow
    # projection that spans several radial tiles.
    return (4 * columns <= properties.warp_size
            and ceildiv(edges, 64) * len(op.meta["generated_specs"]) >= 4 * properties.multi_processor_count)


def run_projection_adjoint(op, x, y, phi, projection, g, graph, bias=None):
    # Differentiating the input gradients along P recovers the first adjoint.
    # Add the optional bias inside each edge weight tile, without storing it.
    dx, dy, dphi, _, _ = projected_edge_adjoint(
        op, x, y, phi, projection, g, None, None, None, projection, graph,
        needs=(True, True, True, False, False), bias=bias,
    )
    dbias = torch.zeros_like(bias) if bias is not None else None
    dp = projection_backward(
        op, x, y, phi, projection, g, graph, needs=(False, False, False, True),
        combine_radial_tiles=True, bias_gradient=dbias,
    )[3]
    return (dx, dy, dphi, dp) if dbias is None else (dx, dy, dphi, dp, dbias)


@lru_cache(maxsize=64)
def affine_schedule(op, radial, nodes, device, *, sharded, packed, wide_edges):
    arch = get_cuda_arch(device)
    specs = op.meta["generated_specs"]
    properties = get_device_properties(device)
    sms = properties.multi_processor_count
    if packed:
        packed_specs = weight_specs(op.meta)
        edges = 24 if wide_edges else 16
        schedule = plan_fp32(packed_specs, 8, nodes, properties, with_bias=True, edges=edges)
        if schedule is not None:
            schedule.update(parameter_ctas=True, trim_w_tail=True, pipeline_projection=True,
                            parameter_tile=PARAMETER_FEATURE_TILE)
            distribute_radial_tiles(schedule, radial, sms)
    else:
        schedule = plan(op, radial, nodes, properties, interleave=True, with_bias=True)
    entry = None
    if schedule is not None and (not sharded or all(
        e["hstride"] >= (e["q"] + e["nodes"] - 1) * spec["d3"] + 3
        for e, spec in zip(schedule["entries"], specs)
    )):
        if sharded:
            schedule["sharded"] = True
            schedule.pop("interleave", None)
        native = load_kernel(
            op, radial, (True, True, True, not packed), schedule, device.index, arch,
            compact_native=True, with_bias=True,
        )
        if native is not None:
            entry = native, schedule['tasks'], sms
    return entry


def run_with_bias(op, x, y, phi, projection, g, graph, bias):
    radial, nodes = phi.shape[1], x.shape[0]
    if not nodes or not y.shape[0] or op.index_bits != 32:
        return None
    moments = run_first_moments(op, x, y, phi, projection, g, graph, bias)
    if moments is not None:
        return moments
    specs = op.meta["generated_specs"]
    dense = y.shape[0] > 16 * nodes
    aligned = projection.data_ptr() % 16 == 0 and projection.size(1) % 4 == 0
    reuse_angular = y.shape[0] >= 12 * nodes and reuse_angular_work(specs, radial)
    packed = (
        (dense and 16 <= radial <= 64 or reuse_angular) and aligned
        and select_fp32_tile(specs, radial, short_projection=True) == 8
        and all(s['out_channels'] % 4 == 0 and s['weight_offset'] % 4 == 0 for s in specs)
    )
    if (packed and reuse_angular
            or use_narrow_edge_adjoint(op, radial, y.shape[0], x.device)):
        return run_projection_adjoint(op, x, y, phi, projection, g, graph, bias)
    if not (1 < radial <= 32 or packed):
        return None
    small = specs and all(max(s["d1"], s["d2"], s["d3"]) <= 3
                          and s["out_channels"] <= 32 for s in specs)
    width = min(16, 1 << (radial - 1).bit_length())
    if not packed and radial % width == 0 and not small:
        return None
    # An unaligned tail and a skewed receiver list limit reuse in the affine tile.
    if (not aligned and width < radial < 2 * width and radial % width
            and 0 < 2 * projection_width(op) <= get_device_properties(x.device).warp_size):
        max_degree, split_nodes = forward_stats(graph)
        if split_nodes and max_degree * nodes > 2 * y.shape[0]:
            return run_projection_adjoint(op, x, y, phi, projection, g, graph, bias)
    shards = ()
    if small and 8 <= radial <= 16:
        order, split_nodes, shift = forward_shards(graph, y.shape[0], nodes)
        if order is None:
            order = graph.node_order
        if order is not None:
            tile_count = sum(ceildiv(s["in_channels"] * s["edge_channels"], 16) for s in specs)
            if (nodes + split_nodes * ((1 << shift) - 1)) * tile_count < 2**31:
                shards = (order, split_nodes, shift)
    entry = affine_schedule(op, radial, nodes, x.device, sharded=bool(shards), packed=packed,
                            wide_edges=packed and y.shape[0] > 32 * nodes)
    if entry is None:
        return None
    native, tasks, sms = entry
    dx, dy, dphi, dbias = (torch.empty_like(t) for t in (x, y, phi, bias))
    dp = torch.empty_like(projection)
    largest = max(dx.numel(), dy.numel(), dphi.numel(), projection.numel(), dbias.numel())
    blocks = min(ceildiv(largest, 256), sms * 32)
    tables = (graph.src, graph.dst_rowptr)
    if packed:
        tables = (graph.src, graph.dst, graph.dst_rowptr)
        edges = y.shape[0]
        shards = (min(ceildiv(edges, 32), 2 * min(32, ceildiv(edges, max(512, 8 * radial)))),)
    native.run(x, y, phi, projection, g, *tables, dx, dy, dphi, dp, tasks, blocks,
               *shards, bias, dbias)
    return dx, dy, dphi, dp, dbias


@lru_cache(maxsize=128)
def backward_schedule(op, radial, nodes, device_id, arch, needs, *, sharded, use_fp32,
                      projection_aligned, dense_projection, short_projection, dense,
                      wide_edges, angular_reuse, try_receiver_tile):
    device = torch.device("cuda", device_id)
    properties = get_device_properties(device)
    index32 = op.index_bits == 32
    specs = op.meta["generated_specs"]
    standard = plan(op, radial, nodes, properties, needs, interleave=index32)
    moment = None
    if (index32 and 8 <= radial <= 32 and nodes >= 2 * properties.multi_processor_count
            and needs == (True,) * 4 and specs and all(
                spec["edge_channels"] == 1 and spec["out_channels"] <= properties.warp_size
                and max(spec["d1"], spec["d2"], spec["d3"]) <= 3 for spec in specs
            )):
        # Reuse the shared moments only when the receiver tile leaves room
        # for three CTAs per SM.
        moment = plan(op, radial, nodes, properties, needs, interleave=index32, narrow_moments=True)
        if (moment is not None
                and moment["shared"] > shared_memory_budget(properties, 3)):
            moment = None
    receivers = tuple(entry for entry in (moment, standard) if entry is not None)
    kernel, schedule = None, standard
    if sharded:
        for receiver in receivers:
            if not all(e["hstride"] >= (e["q"] + e["nodes"] - 1) * spec["d3"] + 3
                       for e, spec in zip(receiver["entries"], specs)):
                continue
            balanced = dict(receiver, sharded=True)
            balanced.pop("interleave", None)
            kernel = load_kernel(op, radial, needs, balanced, device_id, arch, compact_native=True)
            if kernel is not None:
                schedule = balanced
                break
    if kernel is None and use_fp32:
        specs = weight_specs(op.meta)
        aligned_paths = projection_aligned and all(
            spec['out_channels'] % 4 == 0 and spec['weight_offset'] % 4 == 0
            for spec in specs)
        packed_projection = needs[3] and short_projection and aligned_paths
        kt = select_fp32_tile(specs, radial, short_projection=packed_projection)
        # Only the aligned packed consumer has a wide receiver tile.
        if kt is not None and (not dense or (kt == 8 and aligned_paths)):
            edges = 24 if wide_edges else 16
            fp32 = plan_fp32(specs, kt, nodes, properties, edges=edges,
                             compact_pairs=angular_reuse)
            if fp32 is not None:
                if packed_projection:
                    distribute_radial_tiles(fp32, radial, properties.multi_processor_count)
                fp32['parameter_ctas'] = needs[3]
                input_needs = (*needs[:3], False)
                fp32['trim_w_tail'] = packed_projection
                pipelines = (True, False) if aligned_paths or (kt == 8 and needs[3]) else (False,)
                if packed_projection:
                    pipelines = (True,)
                for pipeline in pipelines:
                    fp32['pipeline_projection'] = pipeline
                    fp32['parameter_tile'] = PARAMETER_FEATURE_TILE
                    kernel = load_kernel(op, radial, input_needs, fp32, device_id, arch,
                                         compact_native=dense_projection and packed_projection)
                    if kernel is None and needs[3] and not (dense_projection and packed_projection):
                        fp32['parameter_tile'] = 64
                        kernel = load_kernel(op, radial, input_needs, fp32, device_id, arch)
                    if kernel is not None:
                        if (pipeline and aligned_paths and needs[3]
                                and kt == 8 and radial >= PARAMETER_FEATURE_TILE):
                            shared = wide_receiver_shared(specs, fp32)
                            if shared <= shared_memory_budget(properties, 2):
                                wide = dict(fp32, receiver_wide=True, shared=shared)
                                candidate = load_kernel(op, radial, input_needs, wide, device_id, arch)
                                if candidate is not None:
                                    kernel, fp32 = candidate, wide
                                    tile = wide['parameter_tile']
                                    if pair_parameter_tiles(specs, radial, tile, properties):
                                        paired = dict(wide, parameter_tile=2 * tile)
                                        candidate = load_kernel(op, radial, input_needs, paired, device_id, arch)
                                        if candidate is not None:
                                            kernel, fp32 = candidate, paired
                        schedule = fp32
                        break
    if kernel is None:
        for receiver in receivers:
            kernel = load_kernel(op, radial, needs, receiver, device_id, arch)
            if kernel is not None:
                schedule = receiver
                break
    if kernel is None and standard is not None:
        kernel = load_kernel(op, radial, needs, standard, device_id, arch, skip_padded=False)
    # Reuse the angular contraction across radial tiles if the moment kernel
    # misses its occupancy target.
    if kernel is None and try_receiver_tile:
        specs = weight_specs(op.meta)
        if specs and all(
            max(spec["d1"], spec["d2"]) <= 16
            and 2 * spec["out_channels"] >= ceildiv(spec["out_channels"], 16) * 16
            and spec["out_channels"] % 4 == spec["weight_offset"] % 4 == 0
            for spec in specs
        ):
            compact_pairs = max(spec["in_channels"] * spec["edge_channels"] for spec in specs) < 16
            tiled = plan_fp32(specs, 8, nodes, properties, compact_pairs=compact_pairs)
            if tiled is not None:
                tiled.update(
                    parameter_ctas=True, parameter_tile=PARAMETER_FEATURE_TILE,
                    pipeline_projection=True, trim_w_tail=True,
                )
                input_needs = (*needs[:3], False)
                if dense and not compact_pairs:
                    shared = wide_receiver_shared(specs, tiled)
                    if shared <= shared_memory_budget(properties, 2):
                        wide = dict(tiled, receiver_wide=True, shared=shared)
                        kernel = load_kernel(op, radial, input_needs, wide, device_id, arch)
                        if kernel is not None:
                            schedule = wide
                if kernel is None:
                    kernel = load_kernel(op, radial, input_needs, tiled, device_id, arch)
                    if kernel is not None:
                        schedule = tiled
    return kernel, schedule, properties.multi_processor_count


@torch.no_grad()
def run(op, x, y, phi, projection, g, graph, *, needs=(True, True, True, True)):
    """Return requested gradients without global projected weights or node state."""
    if not any(needs):
        return (None, None, None, None)
    needs = tuple(needs)
    if all(needs[:3]):
        moments = run_first_moments(op, x, y, phi, projection, g, graph, projection_grad=needs[3])
        if moments is not None:
            return moments
    radial, nodes = phi.shape[1], x.shape[0]
    device = x.get_device()
    arch = get_cuda_arch(x.device)
    dense = y.shape[0] > 16 * nodes
    aligned = projection.size(1) % 4 == 0 and projection.data_ptr() % 16 == 0
    # The packed receiver bounds live state to one edge tile.
    angular_reuse = nodes > 0 and y.shape[0] >= 12 * nodes and reuse_angular_work(op.meta["generated_specs"], radial)
    if (nodes > 0 and all(needs) and op.index_bits == 32
            and (angular_reuse and aligned
                 or use_narrow_edge_adjoint(op, radial, y.shape[0], x.device))):
        return run_projection_adjoint(op, x, y, phi, projection, g, graph)
    dense_projection = aligned and (dense and 16 <= radial <= 64 or angular_reuse) and all(needs)
    short_projection = 32 < radial <= 64 or dense_projection
    use_fp32 = (y.shape[0] > 0 and op.index_bits == 32 and needs[:3] == (True, True, True)
                and (not needs[3] or radial >= 128 or short_projection)
                and y.shape[0] >= 12 * nodes)
    projection_aligned = (use_fp32 and (radial >= 128 or needs[3] and short_projection)
                          and aligned)
    split = (None, 0, 0)
    if (op.index_bits == 32 and graph.dst_rowptr.dtype == torch.int32
            and 8 <= radial <= 16 and nodes > 0 and needs == (True,) * 4):
        specs = op.meta["generated_specs"]
        if specs and all(max(s["d1"], s["d2"], s["d3"]) <= 3
                         and s["out_channels"] <= 32 for s in specs):
            order, split_nodes, shift = forward_shards(graph, y.size(0), nodes)
            if order is not None:
                tile_count = sum(ceildiv(s["in_channels"] * s["edge_channels"], 16) for s in specs)
                virtual_rows = nodes + split_nodes * ((1 << shift) - 1)
                if virtual_rows * tile_count < 2**31:
                    split = order, split_nodes, shift
    sharded = split[0] is not None
    wide_edges = dense_projection and use_fp32 and y.shape[0] > 32 * nodes
    kernel, schedule, sms = backward_schedule(
        op, radial, nodes, device, arch, needs, sharded=sharded, use_fp32=use_fp32,
        projection_aligned=projection_aligned, dense_projection=dense_projection,
        short_projection=short_projection, dense=dense, wide_edges=wide_edges,
        angular_reuse=angular_reuse,
        try_receiver_tile=(nodes > 0 and aligned and op.index_bits == 32 and all(needs)
                           and radial > PARAMETER_FEATURE_TILE // 2 and y.shape[0] >= 12 * nodes),
    )
    if kernel is None:
        return projection_backward(op, x, y, phi, projection, g, graph, needs=needs)
    parameter_ctas = schedule.get('parameter_ctas', False)
    outputs = tuple(torch.empty_like(value) if need else None
                    for value, need in zip((x, y, phi, projection), needs))
    largest = max((value.numel() for value in outputs if value is not None), default=0)
    blocks = max(1, min(ceildiv(largest, 256), sms * 32))
    tasks = schedule['tasks'] if y.shape[0] and radial else 0
    if schedule.get("sharded"):
        kernel.run(x, y, phi, projection, g, graph.src, graph.dst_rowptr,
                   *outputs, tasks, blocks, *split)
    elif parameter_ctas:
        edges = y.shape[0]
        splits = min(ceildiv(edges, 32), 2 * min(32, ceildiv(edges, max(512, 8 * radial))))
        kernel.run(x, y, phi, projection, g, graph.src, graph.dst, graph.dst_rowptr,
                   *outputs, tasks, blocks, splits)
    else:
        kernel.run(x, y, phi, projection, g, graph.src, graph.dst_rowptr,
                   *outputs, tasks, blocks)
    return outputs
