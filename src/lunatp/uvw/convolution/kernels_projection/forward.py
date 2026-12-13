"""Fused UVW forward with channel-pair and receiver-group tiles."""

from collections import Counter
from functools import lru_cache
import hashlib
from textwrap import indent

import torch

from .....utils.extension import get_cuda_arch, get_device_properties, load_cuda_extension
from .....utils.precision import float_literal
from .utils import RECEIVER_ROWS, forward_shards


ACCUMULATE_MOMENTS = r'''
template<int Edges, int Pairs, int Features, int Lanes, bool HasBias, int Slots, int Columns>
__device__ __forceinline__ void accumulate_moments(
    const float* angular, const float* radial, int rows, int lane,
    float (&sums)[Slots][Columns], float* bias, int first_feature) {
    #pragma unroll 1
    for (int edge = 0; edge < rows; ++edge) {
        float values[Columns];
        #pragma unroll
        for (int c = 0; c < Columns; ++c) {
            const int k = (lane + c * Lanes) / Pairs;
            values[c] = k < Features ? radial[edge * Features + k] : 0.f;
        }
        #pragma unroll
        for (int slot = 0; slot < Slots; ++slot) {
            const float q = angular[(slot * Edges + edge) * Pairs + lane % Pairs];
            if constexpr (HasBias)
                if (first_feature == 0 && slot % Edges == lane / Pairs) bias[slot / Edges] += q;
            #pragma unroll
            for (int c = 0; c < Columns; ++c) {
                const int k = (lane + c * Lanes) / Pairs;
                if (k < Features) sums[slot][c] = fmaf(values[c], q, sums[slot][c]);
            }
        }
    }
}
'''


def forward_header(op, *, extra_include=''):
    meta = op.meta
    return f'''
#include <torch/extension.h>
#include <ATen/ops/zeros.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
{extra_include}namespace {{
constexpr int64_t InputDim={meta['in1_dim']}ll,EdgeDim={meta['in2_dim']}ll;
constexpr int64_t OutputDim={meta['out_dim']}ll,WeightDim={meta['weight_numel']}ll;'''


CONFIGURE_FORWARD = r'''
template<class Kernel>
bool configure_forward(Kernel kernel, int device, int threads, int shared, int target) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
    cudaFuncAttributes attributes;
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attributes, kernel));
    if (attributes.localSizeBytes != 0) return false;

    int active, shared_per_sm, shared_reserve, threads_per_sm;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, threads, shared));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&shared_per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, device));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&shared_reserve, cudaDevAttrReservedSharedMemoryPerBlock, device));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&threads_per_sm, cudaDevAttrMaxThreadsPerMultiProcessor, device));
    const int shared_per_cta = shared + attributes.sharedSizeBytes + shared_reserve;
    if (shared_per_cta) target = min(target, shared_per_sm / shared_per_cta);
    return active >= max(1, min(target, threads_per_sm / threads));
}
'''


def forward_binding(launch, *, with_bias, guard_radial=False):
    bias = ', const torch::Tensor& bias' if with_bias else ''
    radial = '||!Radial' if guard_radial else ''
    return f'''torch::Tensor forward(const torch::Tensor& x,const torch::Tensor& y,const torch::Tensor& phi,
    const torch::Tensor& projection,const torch::Tensor& src,const torch::Tensor& rowptr,
    const c10::optional<torch::Tensor>& node_order,int64_t split_nodes,int split_shift{bias}) {{
    const c10::cuda::CUDAGuard guard(x.device());
    auto result=at::zeros({{x.size(0),OutputDim}},x.options());
    if(!x.size(0)||!y.size(0){radial}) return result;
    const auto stream=at::cuda::getCurrentCUDAStream(x.get_device());
    const int64_t tasks = x.size(0) + split_nodes * ((int64_t(1) << split_shift) - 1);
{launch}    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return result;
}}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {{m.def("forward",&forward);m.def("configure",&configure);}}
'''


def make_path_plan(op, radial, *, shared_limit, radial_tile=None, with_bias=False):
    pairs_per_block, edges_per_tile, output_tile, threads = 16, 8, 32, 128
    specs = op.meta['generated_specs']
    if not specs or not radial or (radial_tile is None and radial > 32):
        return None
    tiled = radial_tile is not None
    radial_tile = radial if radial_tile is None else min(1 << (radial - 1).bit_length(), radial_tile)
    moments_per_lane = (radial_tile * pairs_per_block + threads - 1) // threads
    max_slots = 16 // moments_per_lane
    if tiled:
        max_slots = max(max_slots, max(spec['d3'] for spec in specs))
    groups = []
    for path, spec in enumerate(specs):
        angular = spec['d3']
        if angular > max_slots:
            return None
        u, v = spec['in_channels'], spec['edge_channels']
        output_tiles = (spec['out_channels'] + output_tile - 1) // output_tile
        group = next((g for g in groups if (g['U'], g['V']) == (u, v)
                      and (not tiled or g['output_tiles'] == output_tiles)
                      and g['slots'] + angular <= max_slots), None)
        if group is None:
            group = dict(U=u, V=v, output_tiles=output_tiles, slots=0, paths=[])
            groups.append(group)
        group['paths'].append(dict(path=path, slot_offset=group['slots'], spec=spec))
        group['slots'] += angular
    for group in groups:
        group['outputs'] = sorted({
            (spec['out_offset'], spec['out_channels'], spec['d3'])
            for spec in (p['spec'] for p in group['paths'])
        })
    slots = max(g['slots'] for g in groups)
    out_slots = max(sum(key[2] for key in g['outputs']) for g in groups)
    pitch = pairs_per_block + 1
    state = slots * radial_tile * pitch
    scratch = max(edges_per_tile * (slots * pairs_per_block + radial_tile),
                  (threads // 32) * output_tile * out_slots)
    shared = 4 * (state + scratch)
    if shared + (4 * slots * pitch if with_bias else 0) > shared_limit:
        return None
    return dict(K=radial_tile, groups=groups, max_slots=slots, state_elements=state, shared_bytes=shared)


def make_path_source(op,radial,plan, *, with_bias=False):
    BP = 16
    radial_tile = plan['K']
    groups=plan['groups']
    contributors=Counter(key for group in groups for key in group['outputs']
                         for _ in range((group['U']*group['V']+BP-1)//BP))
    structs,cases,tiles=[],[],[]
    device_bias = ', const float* bias' if with_bias else ''
    launch_bias = ', bias.data_ptr<float>()' if with_bias else ''
    bias_arg = ', bias' if with_bias else ''
    project_bias = ', const float* bias_state' if with_bias else ''
    bias_slots = plan['max_slots'] * 17 if with_bias else 0
    for gi,group in enumerate(groups):
        pairs = group['U'] * group['V']
        pairs_per_warp = min(4, (pairs + 3) // 4)
        specs=[p['spec'] for p in group['paths']]
        max_columns = max(spec['out_channels'] for spec in specs)
        output_slots={};cursor=0
        for key in group['outputs']:
            for o in range(key[2]):output_slots[key,o]=cursor;cursor+=1
        lines=[f'struct Group{gi} {{',
            f'    static constexpr int UV={pairs}, V={group["V"]};',
            f'    static constexpr int Slots={group["slots"]}, OutSlots={cursor};']
        append_angular_evaluate(lines, group, specs, edge_tile='BE')
        lines.extend(['    __device__ __forceinline__ static void project(float* state,const float* projection,',
            '        float* partial,float* output,int64_t node,int pair_base,bool split,int first_radial'
            + device_bias + project_bias + ') {',
            '        const int t=threadIdx.x,warp=t/32,lane=t%32;',
            '        const int live_radials = Radial == TotalRadial ? Radial : min(Radial, TotalRadial - first_radial);',
            f'        for(int column_base=0;column_base<{max_columns};column_base+=BW) {{',
            '            const int column=column_base+lane;'])
        lines.extend(f'            float m{s}=0.f;' for s in range(cursor))
        for item in group['paths']:
            spec=item['spec'];w,d3=spec['out_channels'],spec['d3'];key=spec['out_offset'],w,d3
            lines.extend(['            static_assert(BP == Warps * 4);',
                '            {',
                '            const int first_pair = pair_base + warp;'])
            valid_column = f'column < {w}' if w % 32 or w < max_columns else 'true'
            for j in range(pairs_per_warp):
                lines.extend([
                    f'            const int local{j} = warp + {j} * Warps;',
                    f'            const int pair{j} = first_pair + {j} * Warps;',
                    f'            const bool valid{j} = (UV % BP == 0 || pair{j} < UV) && {valid_column};'])
            lines.extend([
                '            #pragma unroll 1',
                '            for(int k = 0; k < live_radials; ++k) {',
                f'                const int64_t base = int64_t(first_radial + k) * WeightDim + {spec["weight_offset"]}ll + column;'])
            for j in range(pairs_per_warp):
                lines.append(f'                const float weight{j} = valid{j} '
                             f'? __ldg(projection + base + int64_t(pair{j}) * {w}) : 0.f;')
            for j in range(pairs_per_warp):
                lines.append(f'                if(valid{j}) {{')
                for o in range(d3):
                    out=output_slots[key,o];slot=item['slot_offset']+o
                    lines.append(f'                    m{out} = fmaf(weight{j}, '
                                 f'state[({slot} * Radial + k) * Pitch + local{j}], m{out});')
                lines.append('                }')
            lines.append('            }')
            if with_bias:
                for j in range(pairs_per_warp):
                    lines.extend([
                        f'            if (first_radial == 0 && valid{j}) {{',
                        f'                const float b = __ldg(bias + {spec["weight_offset"]}ll'
                        f' + int64_t(pair{j}) * {w} + column);'])
                    for o in range(d3):
                        out=output_slots[key,o];slot=item['slot_offset']+o
                        lines.append(f'                m{out} = fmaf(b, bias_state[{slot} * Pitch + local{j}], m{out});')
                    lines.append('            }')
            lines.append('            }')
        lines.extend(f'            partial[(warp*OutSlots+{s})*BW+lane]=m{s};' for s in range(cursor))
        lines.extend(['            __syncthreads();','            if(warp==0) {'])
        for key in group['outputs']:
            off,w,d3=key
            for o in range(d3):
                out=output_slots[key,o]
                value='+'.join(f'partial[({warp}*OutSlots+{out})*BW+lane]' for warp in range(4))
                address=f'node*OutputDim+{off}ll+int64_t(column)*{d3}+{o}'
                action=f'atomicAdd(output+{address},value);'
                if contributors[key] == 1:
                    action = f'if (SplitRadial || split) {action} else output[{address}]=value;'
                lines.extend([f'                if(column<{w}) {{',f'                    const float value={value};',
                              f'                    {action}','                }'])
        lines.extend(['            }','            __syncthreads();','        }','    }','};'])
        structs.append('\n'.join(lines))
        first_pair = '0' if pairs <= BP else 'tile.pair'
        cases.append(f'case {gi}: contract<Group{gi}>(x,y,phi,projection,src,result,shared,row,{first_pair},first_radial{bias_arg}); break;')
        tiles.extend(f'{{{gi},{pair}}}' for pair in range(0, pairs, BP))
    bias_local = '\n    float bias_sum[(Group::Slots + BE - 1) / BE] = {};' if with_bias else ''
    bias_sum = 'bias_sum' if with_bias else 'nullptr'
    bias_store = '''
    float* bias_state = shared + BaseSharedBytes / sizeof(float);
    if (first_radial == 0) {
        #pragma unroll
        for (int i = 0; i < (Group::Slots + BE - 1) / BE; ++i) {
            const int slot = t / BP + i * BE;
            if (slot < Group::Slots) bias_state[slot * Pitch + t % BP] = bias_sum[i];
        }
    }
''' if with_bias else ''
    bias_project_args = ', bias, bias_state' if with_bias else ''
    shared_bytes = (f'BaseSharedBytes={plan["shared_bytes"]},SharedBytes=BaseSharedBytes+{bias_slots}*sizeof(float)'
                    if with_bias else f'SharedBytes={plan["shared_bytes"]}')
    header = forward_header(op, extra_include='#include <type_traits>\n')
    launch = f'''    const auto launch = [&](auto sharded) {{
        path_forward<decltype(sharded)::value><<<dim3(tasks*NumTiles, (TotalRadial+Radial-1)/Radial),Threads,SharedBytes,stream>>>(
            x.data_ptr<float>(),y.data_ptr<float>(),phi.data_ptr<float>(),projection.data_ptr<float>(),
            src.data_ptr<int32_t>(),rowptr.data_ptr<EdgeIndex>(),result.data_ptr<float>(),x.size(0),
            tasks,node_order ? node_order->data_ptr<int32_t>() : nullptr,split_nodes,split_shift{launch_bias});
    }};
    if (split_nodes) launch(std::true_type{{}});
    else launch(std::false_type{{}});
'''
    return header + f'''
constexpr int TotalRadial={radial},Radial={radial_tile},BP=16,Pitch=17,BE=8,BW=32,Threads=128,Warps=4;
constexpr bool SplitRadial=Radial<TotalRadial;
constexpr int Acc=(Radial*BP+Threads-1)/Threads,MaxSlots={plan['max_slots']};
constexpr int StateElements={plan['state_elements']},{shared_bytes},NumTiles={len(tiles)};
struct Tile {{int group,pair;}};
__device__ const Tile tiles[]={{ {','.join(tiles)} }};
{RECEIVER_ROWS}
{ACCUMULATE_MOMENTS}
{chr(10).join(structs)}

template<class Group>
__device__ __forceinline__ void contract(const float* x,const float* y,const float* phi,
    const float* projection,const int32_t* src,float* output,
    float* shared,ReceiverRow row,int pair_base,int first_radial{device_bias}) {{
    const EdgeIndex first=row.first,last=row.last;
    const int t=threadIdx.x,pair=pair_base+t%BP;
    float* state=shared;
    float* scratch=shared+StateElements;
    float* angular=scratch;
    float* basis=scratch+MaxSlots*BE*BP;
    float sums[Group::Slots][Acc]={{}};{bias_local}
    for(int64_t edge_base=first;edge_base<last;edge_base+=BE) {{
        const int active=int(last-edge_base<BE?last-edge_base:BE);
        const int64_t edge=edge_base+t/BP;
        if(edge<last && pair<Group::UV) {{
            const int source=__ldg(src+edge);
            Group::evaluate(x,y,source,edge,pair,angular+t);
        }} else {{
            #pragma unroll
            for(int slot=0;slot<Group::Slots;++slot) angular[slot*BE*BP+t]=0.f;
        }}
        for(int index=t;index<BE*Radial;index+=Threads) {{
            const int64_t edge_phi=edge_base+index/Radial;
            const int column = first_radial + index % Radial;
            basis[index] = edge_phi < last && column < TotalRadial
                ? __ldg(phi + edge_phi * TotalRadial + column) : 0.f;
        }}
        __syncthreads();
        if (pair < Group::UV)
            accumulate_moments<BE, BP, Radial, Threads, {str(with_bias).lower()}>(
                angular, basis, active, t, sums, {bias_sum}, first_radial);
        __syncthreads();
    }}
    #pragma unroll
    for(int slot=0;slot<Group::Slots;++slot) {{
        #pragma unroll
        for(int a=0;a<Acc;++a) {{
            const int k=(t+a*Threads)/BP;
            if(k<Radial) state[(slot*Radial+k)*Pitch+t%BP]=sums[slot][a];
        }}
    }}
{bias_store}    __syncthreads();
    Group::project(state,projection,scratch,output,row.node,pair_base,row.split,first_radial{bias_project_args});
}}

template<bool Sharded>
__global__ __launch_bounds__(128) void path_forward(const float* x,const float* y,const float* phi,
    const float* projection,const int32_t* src,const EdgeIndex* rowptr,float* result,int64_t nodes,
    int64_t tasks,const int32_t* node_order,int64_t split_nodes,int split_shift{device_bias}) {{
    extern __shared__ __align__(16) float shared[];
    const int64_t tile_index=int64_t(blockIdx.x)/tasks;
    const int64_t task = blockIdx.x - tile_index * tasks;
    ReceiverRow row;
    if constexpr (Sharded) {{
        row = receiver_row(rowptr, node_order, task, nodes, split_nodes, split_shift);
    }} else {{
        row = {{task, __ldg(rowptr + task), __ldg(rowptr + task + 1), false}};
    }}
    if (row.first == row.last) return;
    const Tile tile=tiles[tile_index];
    const int first_radial = SplitRadial ? int(blockIdx.y) * Radial : 0;
    switch(tile.group) {{
{indent(chr(10).join(cases),'    ')}
    }}
}}
}}
''' + CONFIGURE_FORWARD + r'''
bool configure(int device) {
    const c10::cuda::CUDAGuard guard(device);
    const bool regular = configure_forward(path_forward<false>, device, Threads, SharedBytes, 4);
    const bool sharded = configure_forward(path_forward<true>, device, Threads, SharedBytes, 4);
    return regular && sharded;
}

''' + forward_binding(launch, with_bias=with_bias)


def make_aggregation_plan(op, radial, *, shared_limit, edge_budget, allow_retile=False):
    BP, BN, BE, BW, HALFQ, THREADS = 4, 2, 8, 32, 16, 128
    specs = op.meta['generated_specs']
    if radial < 1 or not specs:
        return None
    kt = min(16, 1 << (radial - 1).bit_length())
    # Reuse CG across twice as many radial columns at the same per-thread state size.
    radial_columns = THREADS // (BN * 2)
    overlay = radial > radial_columns and radial <= 65535 * radial_columns
    if overlay:
        kt, BP = radial_columns, 2
    acc = (kt * BP + THREADS // BN - 1) // (THREADS // BN)
    groups = []
    input_keysets = []
    for path, spec in enumerate(specs):
        if spec['d3'] * acc > 32 or (BN * spec['d3'] + 7) // 8 > 4:
            return None
        key = spec['in_channels'], spec['edge_channels']
        keys = {('x', spec['x_offset'], spec['d1'], term[0]) for term in spec['terms']}
        keys.update(('y', spec['y_offset'], spec['d2'], term[1]) for term in spec['terms'])
        if len(keys) > 32:
            return None
        group = None
        for candidate, candidate_keys in zip(groups, input_keysets):
            if ((candidate['U'], candidate['V']) == key
                    and (candidate['slots'] + spec['d3']) * acc <= 32
                    and len(candidate_keys | keys) <= 32):
                group = candidate
                candidate_keys.update(keys)
                break
        if group is None:
            group = dict(U=key[0], V=key[1], slots=0, paths=[])
            groups.append(group)
            input_keysets.append(keys)
        group['paths'].append(dict(path=path, spec=spec, slot_offset=group['slots']))
        group['slots'] += spec['d3']
    for group in groups:
        group['outputs'] = sorted({(p['spec']['out_offset'], p['spec']['out_channels'], p['spec']['d3'])
                                   for p in group['paths']})
        group['out_slots'] = sum(key[2] for key in group['outputs'])
    slots = max(g['slots'] for g in groups)
    out_slots = max(g['out_slots'] for g in groups)
    max_w = max(s['out_channels'] for s in specs)
    state_cols = (kt * BP + 31) // 32 * 32
    state = BN * slots * state_cols
    # The projection panel follows the output and receives 16-byte asynchronous copies.
    output = (BN * out_slots * max_w + 3) // 4 * 4
    tiled_budget = overlay and allow_retile and 4 * (state + output) > edge_budget
    if tiled_budget:
        # The projection panel is reused across output-column tiles.
        output = (BN * out_slots * min(max_w, BW) + 3) // 4 * 4
    # Overlay uses only register-resident projection panels.
    project_scratch = 0 if overlay else 2 * HALFQ * BW
    projection_elements = state + output + project_scratch
    edge_stride = BN * (slots * BP + kt)
    # The last edge barrier ends the lifetime of the angle and basis tiles.
    # At that point the sums still live in registers and can take over the same shared slab.
    edge_base = 0 if overlay else state + output
    edge_block = BE
    for candidate_be in (32, 16, 8):
        required = max(projection_elements, edge_base + edge_stride * candidate_be)
        if 4 * required <= edge_budget:
            edge_block = candidate_be
            break
    edge_scratch = edge_stride * edge_block
    shared = 4 * max(projection_elements, edge_base + edge_scratch)
    if shared > shared_limit:
        return None
    return dict(KT=kt, BP=BP, BE=edge_block, Overlay=overlay, groups=groups, tiled_budget=tiled_budget)


def make_whole_group_plan(plan, radial, device_shared, receivers=4, *, compact_reduction=False):
    if plan is None:
        return None
    if 8 <= radial <= 32:
        kt = 16 if radial <= 16 else 32
    elif plan['Overlay'] and (plan['KT'], plan['BP'], plan['BE']) == (32, 2, 32):
        kt = 32
    else:
        return None
    contraction_tile = 128 if (receivers == 8 and not compact_reduction) or 16 < radial <= 32 else 64
    pair_tile = contraction_tile // kt
    edge_tile = kt // 2 if receivers == 16 else kt
    receiver_padding = 32 if receivers == 8 else 16 if receivers == 16 else 0
    panel_bytes = 4 * max(receivers * (edge_tile * kt + receiver_padding), contraction_tile * 32)
    budget = device_shared - panel_bytes
    max_slots = min(64 * (128 // receivers) // contraction_tile,
                    budget // (4 * receivers * contraction_tile))
    by_channels = {}
    for group in plan['groups']:
        by_channels.setdefault((group['U'], group['V']), []).extend(group['paths'])

    packed = []
    for (u, v), paths in by_channels.items():
        groups = []
        for item in sorted(paths, key=lambda p: (p['spec']['out_offset'], -len(p['spec']['terms']))):
            spec = item['spec']
            angular = spec['d3']
            if angular > max_slots:
                return None
            output = spec['out_offset'], spec['out_channels'], angular
            keys = {('x', spec['x_offset'], spec['d1'], i) for i, _, _, _ in spec['terms']}
            keys.update(('y', spec['y_offset'], spec['d2'], j) for _, j, _, _ in spec['terms'])
            eligible = [g for g in groups if g['slots'] + angular <= max_slots
                        and len(g['input_keys'] | keys) <= 32]
            if eligible:
                group = max(eligible, key=lambda g: (output in g['outputs'],
                            len(g['input_keys'] & keys), g['slots']))
            else:
                group = dict(U=u, V=v, slots=0, max_d3=0, paths=[], outputs=set(),
                             input_keys=set(), receivers=receivers)
                groups.append(group)
            group['paths'].append(dict(item, slot_offset=group['slots']))
            group['slots'] += angular
            group['max_d3'] = max(group['max_d3'], angular)
            group['outputs'].add(output)
            group['input_keys'].update(keys)
        for group in groups:
            group['outputs'] = sorted(group['outputs'])
            del group['input_keys']
        packed.extend(groups)
    peak = max(4 * group['receivers'] * contraction_tile * group['slots'] for group in packed)
    return dict(plan, KT=kt, BP=pair_tile, BE=edge_tile, whole_groups=packed,
                shared_bytes=peak + panel_bytes, receivers=receivers, compact_reduction=compact_reduction)


def append_angular_evaluate(lines, group, specs, *, edge_tile='Edges'):
    xkeys = sorted({(s['x_offset'], s['d1'], t[0]) for s in specs for t in s['terms']})
    ykeys = sorted({(s['y_offset'], s['d2'], t[1]) for s in specs for t in s['terms']})
    xi, yi = {key: i for i, key in enumerate(xkeys)}, {key: i for i, key in enumerate(ykeys)}
    lines.extend(['    __device__ __forceinline__ static void evaluate(const float* x,const float* y,',
                  '        int source,int64_t edge,int pair,float* angular) {',
                  '        const int u=pair/V,v=pair%V;'])
    for i, (off, d, c) in enumerate(xkeys):
        lines.append(f'        const float x{i}=__ldg(x+int64_t(source)*InputDim+{off}ll+int64_t(u)*{d}+{c});')
    for j, (off, d, c) in enumerate(ykeys):
        lines.append(f'        const float y{j}=__ldg(y+edge*EdgeDim+{off}ll+int64_t(v)*{d}+{c});')
    lines.extend(f'        float z{s}=0.f;' for s in range(group['slots']))
    for item in group['paths']:
        s, base = item['spec'], item['slot_offset']
        for i, j, o, coefficient in s['terms']:
            lines.append(f'        z{base+o}=fmaf({float_literal(coefficient)}*x{xi[s["x_offset"],s["d1"],i]},y{yi[s["y_offset"],s["d2"],j]},z{base+o});')
    lines.extend(f'        angular[{s}*{edge_tile}*BP]=z{s};' for s in range(group['slots']))
    lines.append('    }')


def make_whole_group_source(op, radial, plan, *, with_bias=False):
    kt, pair_tile, edge_tile = (plan[field] for field in ('KT', 'BP', 'BE'))
    receivers = plan['receivers']
    sixteen = receivers == 16
    compact = plan.get('compact_reduction', False)
    packed_moments = (compact or sixteen) and not with_bias
    warp_receivers = 16 if sixteen else 8
    receiver_lanes = 128 // warp_receivers
    # When the radial tail already has padding, use its first lane for the
    # constant basis. Full tiles use a compact, separate CG moment instead.
    padded_bias = with_bias and radial % kt != 0
    bias_moments = with_bias and not padded_bias
    declarations, cases, tiles = [], [], []
    device_bias = ', const float* bias' if with_bias else ''
    launch_bias = ', bias.data_ptr<float>()' if with_bias else ''
    bias_arg = ', bias' if with_bias else ''
    bias_state_parameter = ', const float* bias_state' if bias_moments else ''
    project_bias_args = bias_arg + (', bias_state' if bias_moments else '')
    path_bias_parameter = device_bias if padded_bias else ''
    path_bias_arg = bias_arg if padded_bias else ''
    for gi, group in enumerate(plan['whole_groups']):
        specs = [item['spec'] for item in group['paths']]
        output_paths = {key: [] for key in group['outputs']}
        moment_stores = []
        for item in group['paths']:
            spec, slot = item['spec'], item['slot_offset']
            name = f'Path{item["path"]}'
            key = spec['out_offset'], spec['out_channels'], spec['d3']
            output_paths[key].append(name)
            angular = spec['d3']
            # Park the scalar tail beside the vector-aligned moments.
            vector_components = angular - 1
            pack = (vector_components if packed_moments and 2 <= vector_components <= 4
                    and vector_components.bit_count() == 1 else 0)
            packing = f"MomentPack={pack}, " if packed_moments else ""
            declarations.append(f'''struct {name} {{
    static constexpr int UV={group['U'] * group['V']}, W={spec['out_channels']}, D3={angular};
    static constexpr int {packing}StateRow={receivers * slot};
    static constexpr int64_t WeightOffset={spec['weight_offset']}ll;
}};''')
            for c in range(angular):
                if c < pack:
                    address = f'{receivers * slot} * RealQ + (node * RealQ + (q ^ node)) * {pack} + {c}'
                elif pack:
                    address = f'({receivers * (slot + pack)} + node) * RealQ + (q ^ node)'
                else:
                    row = f'{receivers*slot}+node*{angular}+{c}'
                    address = f'moment_offset({row},q)'
                moment_stores.append(f'            state[{address}]=sums[{slot+c}][r];')
        lines = [f'struct Group{gi} {{',
                 f'    static constexpr int UV={group["U"] * group["V"]}, V={group["V"]};',
                 f'    static constexpr int Receivers={receivers}, Slots={group["slots"]}, MaxD3={group["max_d3"]};']
        append_angular_evaluate(lines, group, specs)
        lines.extend(['    template<int Radials> __device__ __forceinline__ static void store(',
            '        float* state,const float (&sums)[Slots][Radials],int node,int local) {',
            '        #pragma unroll', '        for(int r=0;r<Radials;++r) {',
            '            const int q=local+r*(Threads/Receivers);'])
        lines.extend(moment_stores)
        lines.extend(['        }', '    }'])
        lines.extend([
            '    __device__ __forceinline__ static void project(float* state,',
            '        const float* projection,float* result,int64_t node_base,const int32_t* receiver_nodes,',
            '        int feature,int pair,unsigned mask' + device_bias + bias_state_parameter + ') {'])
        for (off, _, _), paths in output_paths.items():
            lines.append(f'        project_output<Receivers,{off}ll,{",".join(paths)}>'
                         '(state,state+Receivers*Slots*RealQ,projection,result,node_base,receiver_nodes,'
                         f'feature,pair,mask{project_bias_args});')
        lines.extend(['    }', '};'])
        declarations.append('\n'.join(lines))
        cases.append(f'case {gi}: contract_group<Group{gi}>'
                     '(x,y,phi,projection,src,rowptr,result,shared,node_base,tile.pair,nodes,feature,'
                     f'node_order,split_nodes,split_shift,receiver_nodes{bias_arg}); break;')
        tiles.extend(f'{{{gi},{pair}}}' for pair in range(0, group['U']*group['V'], pair_tile))
    decl = '\n'.join(declarations)
    dispatch = indent('\n'.join(cases),'    ')
    if sixteen:
        task_setup = '''    const Tile tile = tiles[blockIdx.y];
    const int64_t node_base = int64_t(blockIdx.x) * ReceiversPerBlock;
    const int feature = int(blockIdx.z) * KT;'''
        grid = 'dim3(row_blocks, NumTiles, (Radial + KT - 1) / KT)'
    else:
        task_setup = '''    const int64_t rows = (tasks + ReceiversPerBlock - 1) / ReceiversPerBlock;
    const Tile tile = tiles[blockIdx.x / rows];
    const int64_t node_base = (blockIdx.x % rows) * ReceiversPerBlock;
    const int feature=int(blockIdx.y)*KT;'''
        grid = 'dim3(row_blocks * NumTiles, (Radial + KT - 1) / KT)'
    if bias_moments:
        bias_slots = max(g['receivers'] * g['slots'] * pair_tile for g in plan['whole_groups'])
        shared_bytes = f'BaseSharedBytes={plan["shared_bytes"]}, SharedBytes=BaseSharedBytes+{bias_slots}*sizeof(float)'
    else:
        shared_bytes = f'SharedBytes={plan["shared_bytes"]}'
    bias_local = f'''
    float* bias_state = feature == 0 ? shared + BaseSharedBytes / sizeof(float) : nullptr;
    if (bias_state) {{
        for (int i = t; i < Receivers * Group::Slots * BP; i += Threads)
            bias_state[i] = 0.f;
        if constexpr (Receivers == {warp_receivers}) __syncthreads();
    }}''' if bias_moments else ''
    bias_accumulate = '''        if (bias_state) {
            const int pair = local % BP;
            const bool valid_pair = Group::UV % BP == 0 || pair_base + pair < Group::UV;
            #pragma unroll 1
            for (int slot = 0; slot < Group::Slots; ++slot) {
                float sum = 0.f;
                if (valid_pair) {
                    #pragma unroll 1
                    for (int edge = local / BP; edge < rows; edge += NodeLanes / BP)
                        sum += angular[(slot * Edges + edge) * BP + pair];
                }
                #pragma unroll
                for (int step = NodeLanes / 2; step >= BP; step /= 2)
                    sum += __shfl_down_sync(0xffffffffu, sum, step, NodeLanes);
                if (local < BP) bias_state[(slot * Receivers + ni) * BP + pair] += sum;
            }
        }
''' if bias_moments else ''
    bias_project = r'''
template<class Path, int Receivers>
__device__ __forceinline__ float project_bias(
    const float* moments, const float* bias, int receiver, int component, int pair_base, int w, float value) {
    #pragma unroll
    for (int p = 0; p < BP; ++p) {
        const int pair = pair_base + p;
        if (Path::UV % BP == 0 || pair < Path::UV) {
            const float b = __ldg(bias + Path::WeightOffset + int64_t(pair) * Path::W + w);
            value = fmaf(b, moments[(Path::StateRow + component * Receivers + receiver) * BP + p], value);
        }
    }
    return value;
}

''' if bias_moments else ''
    bias_epilogue = '''
                if (bias_state) {
                    value = project_bias<First, Receivers>(
                        bias_state, bias, receiver, component, pair_base, base + w, value);
                    ((value = project_bias<Rest, Receivers>(
                        bias_state, bias, receiver, component, pair_base, base + w, value)), ...);
                }''' if bias_moments else ''
    projection_valid = 'FullRadial || k <= Radial' if padded_bias else 'FullRadial || k < Radial'
    projection_aligned = ' && !(reinterpret_cast<uintptr_t>(bias) & 15)' if padded_bias else ''
    projection_row = '(k == Radial ? bias : projection + int64_t(k) * WeightDim)' if padded_bias else 'projection + int64_t(k) * WeightDim'
    constant_vector = '''                if (feature + k == Radial) {
                    *reinterpret_cast<float4*>(radial_tile + 4 * vector) = make_float4(1.f, 0.f, 0.f, 0.f);
                    continue;
                }
''' if padded_bias else ''
    radial_padding = '(feature + k == Radial ? 1.f : 0.f)' if padded_bias else '0.f'
    columns = 'MC' if packed_moments else '4'
    columns_parameter = ', int MC' if packed_moments else ''
    columns_argument = ', MC' if packed_moments else ''
    warp_epilogue = sixteen and packed_moments
    projection_unroll = 8 if compact or warp_epilogue else 4
    split_setup = '    const int split = threadIdx.x / SliceThreads;'
    emit_loop = '''        __syncthreads();
        #pragma unroll
        for (int i = threadIdx.x; i < Rows * 32; i += Threads) {'''
    if warp_epilogue:
        # Keep each receiver's projection shards and output writes in one warp
        # when the row groups exactly fill the tile.
        split_setup = '''    constexpr int WarpSlice = 32 / Splits, RowsPerWarpSlice = WarpSlice / ColumnLanes;
    constexpr bool WarpOwned = 4 * RowsPerWarpSlice * MR == Rows;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int split = WarpOwned ? lane / WarpSlice : threadIdx.x / SliceThreads;
    const int row = WarpOwned ? MR * (warp * RowsPerWarpSlice + (lane % WarpSlice) / ColumnLanes)
                              : original_row;
    constexpr int EmitLanes = WarpOwned ? 32 : Threads;
    constexpr int EmitCount = Rows * 32 * EmitLanes / Threads;
    const int emit_base = (threadIdx.x / EmitLanes) * EmitCount;'''
        emit_loop = '''        if constexpr (WarpOwned) __syncwarp();
        else __syncthreads();
        #pragma unroll
        for (int offset = threadIdx.x % EmitLanes; offset < EmitCount; offset += EmitLanes) {
            const int i = emit_base + offset;'''
    projection_shape = f'''    constexpr int MR = Receivers == {warp_receivers} && D3 == 1 ? 2 : 4;
    const int row = MR * ((threadIdx.x % SliceThreads) / 8), column = 4 * (threadIdx.x % 8);'''
    load_moments = '''            if constexpr (MR == 2) {
                asm("ld.shared.v2.f32 {%0,%1}, [%2];" : "=f"(a[0]), "=f"(a[1]) : "r"(x));
            } else {
                asm("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];"
                    : "=f"(a[0]), "=f"(a[1]), "=f"(a[2]), "=f"(a[3]) : "r"(x));
            }'''
    load_projection = '''            asm("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];"
                : "=f"(b[0]), "=f"(b[1]), "=f"(b[2]), "=f"(b[3]) : "r"(p));'''
    if packed_moments:
        # One row group covers exactly one receiver's components. Pack the
        # first D3 - 1 components for a vector read and place the last in a plane.
        row_name = 'original_row' if warp_epilogue else 'row'
        projection_shape = f'''    constexpr int MR = First::MomentPack ? D3 : Receivers == {warp_receivers} && D3 == 1 ? 2 : 4;
    constexpr int MC = MR > 4 ? 2 : 4, ColumnLanes = 32 / MC;
    const int {row_name} = MR * ((threadIdx.x % SliceThreads) / ColumnLanes);
    const int column = MC * (threadIdx.x % ColumnLanes);'''
        load_moments = '''            if constexpr (Path::MomentPack) {
                constexpr int Pack = Path::MomentPack;
                const int receiver = row / MR, k = q ^ receiver;
                const float* path = moments + Path::StateRow * RealQ;
                const unsigned packed = unsigned(__cvta_generic_to_shared(
                    path + (receiver * RealQ + k) * Pack));
                if constexpr (Pack == 4) {
                    asm("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];"
                        : "=f"(a[0]), "=f"(a[1]), "=f"(a[2]), "=f"(a[3]) : "r"(packed));
                } else {
                    asm("ld.shared.v2.f32 {%0,%1}, [%2];" : "=f"(a[0]), "=f"(a[1]) : "r"(packed));
                }
                a[Pack] = path[(Pack * Receivers + receiver) * RealQ + k];
            } else {
''' + indent(load_moments, '    ') + '\n            }'
        load_projection = '''            if constexpr (MC == 2) {
                asm("ld.shared.v2.f32 {%0,%1}, [%2];" : "=f"(b[0]), "=f"(b[1]) : "r"(p));
            } else {
''' + indent(load_projection, '    ') + '\n            }'
    launch = f'''    const int64_t row_blocks = (tasks + ReceiversPerBlock - 1) / ReceiversPerBlock;
    aggregation_forward<<<{grid},Threads,SharedBytes,stream>>>(
        x.data_ptr<float>(),y.data_ptr<float>(),phi.data_ptr<float>(),projection.data_ptr<float>(),
        src.data_ptr<int32_t>(),rowptr.data_ptr<EdgeIndex>(),result.data_ptr<float>(),x.size(0),
        tasks,node_order ? node_order->data_ptr<int32_t>() : nullptr,split_nodes,split_shift{launch_bias});
'''
    return forward_header(op) + f'''
constexpr int Radial={radial},KT={kt},BP={pair_tile},Edges={edge_tile},RealQ=KT*BP,Threads=128;
constexpr int {shared_bytes};
constexpr int ReceiversPerBlock={receivers},NumTiles={len(tiles)};
constexpr bool FullRadial = Radial % KT == 0;
{RECEIVER_ROWS}
{ACCUMULATE_MOMENTS}
__device__ __forceinline__ int moment_offset(int row, int q) {{
    const int group = row / 4;
    return group * 4 * RealQ + 4 * (q ^ (group & 7)) + row % 4;
}}

template<class Path, int Receivers, int Splits, int MR{columns_parameter}>
__device__ __forceinline__ void project_path_tile(
    const float* moments, float* panel, const float* projection, int feature,
    int pair_base, int column_base, int row, int column, int split, float (&sums)[MR][{columns}]{path_bias_parameter}) {{
    constexpr int Rows = Receivers * Path::D3;
    constexpr bool AlignedRows = WeightDim % 4 == 0 && Path::W % 4 == 0
                                 && Path::WeightOffset % 4 == 0;
    const bool aligned = !(reinterpret_cast<uintptr_t>(projection) & 15){projection_aligned};
    #pragma unroll
    for (int vector = threadIdx.x; vector < RealQ * 8; vector += Threads) {{
        const int q = vector / 8, w = column_base + 4 * (vector % 8);
        const int k = feature + q / BP, pair = pair_base + q % BP;
        const bool valid = ({projection_valid})
                         && (Path::UV % BP == 0 || pair < Path::UV) && w < Path::W;
        const unsigned dst = unsigned(__cvta_generic_to_shared(panel + 4 * vector));
        if (AlignedRows && aligned) {{
            const float* p = valid ? {projection_row} + Path::WeightOffset
                                              + int64_t(pair) * Path::W + w : projection;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(dst), "l"(p), "r"(valid ? 16 : 0) : "memory");
            continue;
        }}
        float a = 0.f, b = 0.f, c = 0.f, d = 0.f;
        if (valid) {{
            const float* p = {projection_row} + Path::WeightOffset
                           + int64_t(pair) * Path::W + w;
            a = __ldg(p);
            b = w + 1 < Path::W ? __ldg(p + 1) : 0.f;
            c = w + 2 < Path::W ? __ldg(p + 2) : 0.f;
            d = w + 3 < Path::W ? __ldg(p + 3) : 0.f;
        }}
        asm volatile("st.shared.v4.f32 [%0], {{%1,%2,%3,%4}};"
                     :: "r"(dst), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
    }}
    if (AlignedRows && aligned) {{
        asm volatile("cp.async.commit_group;" ::: "memory");
        asm volatile("cp.async.wait_group 0;" ::: "memory");
    }}
    __syncthreads();
    if (row < Rows && column_base + column < Path::W) {{
        constexpr int Slice = RealQ / Splits;
        #pragma unroll {projection_unroll}
        for (int i = 0; i < Slice; ++i) {{
            const int q = split * Slice + i;
            const unsigned x = unsigned(__cvta_generic_to_shared(
                moments + moment_offset(Path::StateRow + row, q)));
            const unsigned p = unsigned(__cvta_generic_to_shared(panel + 32 * q + column));
            float a[MR], b[{columns}];
{load_moments}
{load_projection}
            #pragma unroll
            for (int r = 0; r < MR; ++r) {{
                #pragma unroll
                for (int w = 0; w < {columns}; ++w) sums[r][w] = fmaf(a[r], b[w], sums[r][w]);
            }}
        }}
    }}
    __syncthreads();
}}

{bias_project}template<int Receivers, int64_t OutputOffset, class First, class... Rest>
__device__ __forceinline__ void project_output(
    const float* moments, float* panel, const float* projection, float* result,
    int64_t node_base, const int32_t* receiver_nodes, int feature, int pair_base, unsigned active_nodes{device_bias}{bias_state_parameter}) {{
    constexpr int D3 = First::D3, Rows = Receivers * D3, W = First::W;
    constexpr int Splits = Rows <= 12 ? 4 : Rows <= 28 ? 2 : 1;
    constexpr int SliceThreads = Threads / Splits;
    static_assert(((Rest::D3 == D3 && Rest::W == W) && ...));
    static_assert(Rows <= 64 && First::StateRow % 4 == 0 && ((Rest::StateRow % 4 == 0) && ...));
{projection_shape}
{split_setup}
    for (int base = 0; base < W; base += 32) {{
        float sums[MR][{columns}]{{}};
        project_path_tile<First, Receivers, Splits, MR{columns_argument}>(moments, panel, projection, feature, pair_base,
                                                   base, row, column, split, sums{path_bias_arg});
        (project_path_tile<Rest, Receivers, Splits, MR{columns_argument}>(moments, panel, projection, feature, pair_base,
                                                   base, row, column, split, sums{path_bias_arg}), ...);
        static_assert(Splits * Rows <= RealQ);
        const int columns = min(W - base, 32);
        #pragma unroll
        for (int r = 0; r < MR; ++r) {{
            if (row + r >= Rows) continue;
            const int receiver = (row + r) / D3, component = (row + r) % D3;
            if (!(active_nodes & (1u << receiver))) continue;
            #pragma unroll
            for (int w = 0; w < {columns}; ++w) {{
                if (column + w < columns) {{
                    panel[((split * Receivers + receiver) * 32 + column + w) * D3 + component] = sums[r][w];
                }}
            }}
        }}
{emit_loop}
            const int receiver = i / (32 * D3), w = (i / D3) % 32, component = i % D3;
            if ((active_nodes & (1u << receiver)) && w < columns) {{
                const int64_t node = receiver_nodes ? receiver_nodes[receiver] : node_base + receiver;
                const auto index = node * OutputDim + OutputOffset
                                 + int64_t(base + w) * D3 + component;
                float value = panel[i];
                #pragma unroll
                for (int shard = 1; shard < Splits; ++shard) {{
                    value += panel[shard * Rows * 32 + i];
                }}
{bias_epilogue + chr(10) if bias_moments else ''}                atomicAdd(result + index, value);
            }}
        }}
        __syncthreads();
    }}
}}

template<class Group>
__device__ __forceinline__ void contract_group(const float* x,const float* y,const float* phi,
    const float* projection,const int32_t* src,const EdgeIndex* rowptr,float* result,
    float* shared,int64_t node_base,int pair_base,int64_t nodes,int feature,
    const int32_t* node_order,int64_t split_nodes,int split_shift,int32_t* receiver_nodes{device_bias}) {{
    constexpr int Receivers=Group::Receivers,NodeLanes=Threads/Receivers,Radials=RealQ/NodeLanes;
    constexpr int StateElements=Receivers*Group::Slots*RealQ;
    constexpr int ReceiverPad = NodeLanes == {receiver_lanes} ? {receiver_lanes} : 0;
    static_assert(RealQ%NodeLanes==0 && Radials*Group::Slots<=64);
    static_assert((StateElements + Receivers * (Edges * KT + 2 * ReceiverPad)) * 4 <= SharedBytes);
    static_assert(Edges*BP{'<=' if sixteen else '=='}RealQ);
    const int t=threadIdx.x,lane=t%32,ni=t/NodeLanes,local=t%NodeLanes;
    const auto row = receiver_row(rowptr, node_order, node_base + ni, nodes, split_nodes, split_shift);
    bool has_edges;
    if (node_order) {{
        if (local == 0) receiver_nodes[ni] = row.first < row.last ? int32_t(row.node) : -1;
        __syncthreads();
        has_edges = lane < Receivers && receiver_nodes[lane] >= 0;
    }} else {{
        const int64_t probe = node_base + lane;
        has_edges = lane < Receivers && probe < nodes && __ldg(rowptr + probe) < __ldg(rowptr + probe + 1);
    }}
    const unsigned active_nodes = __ballot_sync(0xffffffff, has_edges);
    if(!active_nodes) return;
    const EdgeIndex first = row.first, last = row.last;
    const int64_t degree = int64_t(last) - first;
    float* angular = shared + ni * (Group::Slots * Edges * BP + ReceiverPad);
    float sums[Group::Slots][Radials] = {{}};{bias_local}
    for (int64_t offset = 0;; offset += Edges) {{
        const int rows = int(max(int64_t(0), min(int64_t(Edges), degree - offset)));
        float* radial_tile = shared + StateElements + Receivers * ReceiverPad
                           + ni * (Edges * KT + ReceiverPad);
        const bool aligned = Radial % 4 == 0 && !(reinterpret_cast<uintptr_t>(phi) & 15);
        if (aligned) {{
            for (int vector = local; vector < rows * KT / 4; vector += NodeLanes) {{
                const int e = vector / (KT / 4), k = 4 * (vector % (KT / 4));
{constant_vector}                const bool valid = FullRadial || feature + k < Radial;
                const float* p = valid ? phi + (int64_t(first) + offset + e) * Radial + feature + k : phi;
                const unsigned address = unsigned(__cvta_generic_to_shared(radial_tile + 4 * vector));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                             :: "r"(address), "l"(p), "r"(valid ? 16 : 0) : "memory");
            }}
            asm volatile("cp.async.commit_group;" ::: "memory");
        }} else {{
            for (int index = local; index < rows * KT; index += NodeLanes) {{
                const int e = index / KT, k = index % KT;
                radial_tile[index] = FullRadial || feature + k < Radial
                    ? __ldg(phi + (int64_t(first) + offset + e) * Radial + feature + k) : {radial_padding};
            }}
        }}
        for(int index=local;index<rows*BP;index+=NodeLanes) {{
            const int pair=pair_base+index%BP;
            if(Group::UV%BP==0 || pair<Group::UV) {{
                const int64_t edge=int64_t(first)+offset+index/BP;
                Group::evaluate(x,y,__ldg(src+edge),edge,pair,angular+index);
            }}
        }}
        if (aligned) asm volatile("cp.async.wait_group 0;" ::: "memory");
        if constexpr (Receivers == {warp_receivers}) __syncwarp();
        else __syncthreads();
        if (Group::UV % BP == 0 || pair_base + local % BP < Group::UV)
            accumulate_moments<Edges, BP, KT, NodeLanes, false>(
                angular, radial_tile, rows, local, sums, nullptr, feature);
{bias_accumulate}        if constexpr (Receivers == {warp_receivers}) {{
            __syncwarp();
            if (!__any_sync(0xffffffff, offset + Edges < degree)) break;
        }} else if (!__syncthreads_or(offset + Edges < degree)) {{
            break;
        }}
    }}
    if constexpr (Receivers == {warp_receivers}) __syncthreads();
    Group::store(shared,sums,ni,local);
    __syncthreads();
    Group::project(shared,projection,result,node_base,node_order ? receiver_nodes : nullptr,
                   feature,pair_base,active_nodes{project_bias_args});
}}

{decl}
struct Tile {{int group,pair;}};
__device__ const Tile tiles[]={{ {','.join(tiles)} }};
__global__ __launch_bounds__(128,{plan.get('min_ctas', 4 if compact else 3)}) void aggregation_forward(const float* x,const float* y,
    const float* phi,const float* projection,const int32_t* src,const EdgeIndex* rowptr,
    float* result,int64_t nodes,int64_t tasks,const int32_t* node_order,int64_t split_nodes,int split_shift{device_bias}) {{
    extern __shared__ __align__(16) float shared[];
    __shared__ int32_t receiver_nodes[{warp_receivers}];
{task_setup}
    switch(tile.group) {{
{dispatch}
    }}
}}
}}
''' + CONFIGURE_FORWARD + f'''
bool configure(int device) {{
    const c10::cuda::CUDAGuard guard(device);
    return configure_forward(aggregation_forward, device, 128, SharedBytes,
                             {plan.get('min_ctas', 4 if compact else 3)});
}}
''' + forward_binding(launch, with_bias=with_bias, guard_radial=True)

def fit_forward_residency(plan, whole, radial, properties, pairs):
    receivers = whole['receivers']
    kt, pair_tile = whole['KT'], whole['BP']
    state = max(4 * receivers * g['slots'] * kt * pair_tile for g in whole['whole_groups'])
    moment_bytes = state // kt if radial % kt == 0 else 0
    shared_per_sm = properties.shared_memory_per_multiprocessor
    reserved = shared_per_sm - properties.shared_memory_per_block_optin + 4 * max(8, receivers)
    resident = shared_per_sm // (whole['shared_bytes'] + moment_bytes + reserved)
    if resident >= 4:
        return whole
    panel = whole['shared_bytes'] - state
    room = shared_per_sm // 4 - reserved - panel
    # The affine moment has one entry per channel pair instead of KT.
    budget = panel + room * kt // (kt + 1) if moment_bytes else panel + room
    tighter = make_whole_group_plan(plan, radial, budget, receivers,
                                    compact_reduction=whole['compact_reduction'])
    if tighter is None:
        return whole
    tiles = sum((g['U'] * g['V'] + tighter['BP'] - 1) // tighter['BP']
                for g in tighter['whole_groups'])
    if tiles * resident >= pairs * 4:
        return whole
    return dict(tighter, min_ctas=4)


@lru_cache(maxsize=64)
def forward_choices(op, radial, device, *, allow_paths=True, allow_wide_groups=True,
                    allow_retile=True, with_bias=False):
    properties = get_device_properties(device)
    budget = properties.shared_memory_per_block
    per_sm = properties.shared_memory_per_multiprocessor
    edge_budget = min(budget, per_sm // 4 - (per_sm - properties.shared_memory_per_block_optin))
    path = make_path_plan(op, radial, shared_limit=budget,
                          with_bias=with_bias) if allow_paths else None
    specs = op.meta['generated_specs']
    # A full radial tile amortizes a wide projection panel over eight receivers.
    wide_groups = (
        allow_wide_groups and 8 <= radial <= 16
        and any(spec['out_channels'] >= 64 for spec in specs)
        and all(spec['out_channels'] % 4 == 0 for spec in specs)
    )
    if path is not None and not wide_groups:
        return ((1, 'paths', path, forward_layout('paths', path)),)
    plan = make_aggregation_plan(op, radial, shared_limit=budget, edge_budget=edge_budget,
                                 allow_retile=allow_retile)
    groups = (4,)
    if wide_groups:
        groups = (8, 4) if path is None else (8,)
    retile = wide_groups and allow_retile and op.index_bits == 32 and not with_bias
    max_components = max((spec['d3'] for spec in specs), default=0)
    if retile and max_components <= 3 and all(spec['out_channels'] >= 96 for spec in specs):
        groups = (16, *groups)
    plans = []
    for receivers in groups:
        whole = make_whole_group_plan(plan, radial, budget, receivers)
        if whole is None:
            continue
        minimum_nodes = 1
        if radial <= 32 or plan['tiled_budget']:
            # Larger groups need enough independent CTAs to hide panel loads.
            pairs = sum((group['U'] * group['V'] + whole['BP'] - 1) // whole['BP']
                        for group in whole['whole_groups'])
            if receivers == 16 and pairs > 65535:
                continue
            tiles_per_group = pairs
            min_tiles = properties.multi_processor_count * (2 if receivers >= 8 else 1)
            if plan['tiled_budget']:
                kt = whole['KT']
                tiles_per_group *= (radial + kt - 1) // kt
                min_tiles = (min_tiles + 1) // 2
            minimum_nodes = ((min_tiles - 1) // tiles_per_group) * receivers + 1
            if allow_retile and with_bias and receivers >= 8:
                whole = fit_forward_residency(plan, whole, radial, properties, pairs)
            if retile and receivers == 8 and max_components > 3:
                compact = make_whole_group_plan(plan, radial, edge_budget, receivers, compact_reduction=True)
                if compact is not None:
                    compact_pairs = sum((group['U'] * group['V'] + compact['BP'] - 1) // compact['BP']
                                        for group in compact['whole_groups'])
                    if compact_pairs <= pairs and len(compact['whole_groups']) < len(whole['whole_groups']):
                        whole = compact
        plans.append((minimum_nodes, 'aggregation', whole))
    if path is not None:
        plans.append((1, 'paths', path))
    return tuple((minimum, family, plan, forward_layout(family, plan))
                 for minimum, family, plan in plans)


def forward_layout(family, plan):
    if family == 'aggregation':
        groups = plan['whole_groups']
        tile = (plan['receivers'], plan['KT'], plan['BP'], plan['BE'],
                plan['compact_reduction'], plan.get('min_ctas'))
    else:
        groups = plan['groups']
        tile = (plan['K'],)
    paths = tuple(tuple(path['path'] for path in group['paths']) for group in groups)
    return family, tile, plan['shared_bytes'], paths


@lru_cache(maxsize=32)
def receiver_plan(op, radial, device, *, with_bias):
    shared_limit = get_device_properties(device).shared_memory_per_block_optin
    for radial_tile in (16, 8, 4, 2, 1):
        plan = make_path_plan(op, radial, radial_tile=radial_tile, with_bias=with_bias,
                              shared_limit=shared_limit)
        if plan is not None:
            return plan, forward_layout('receiver', plan)
    raise ValueError("UVW projection does not fit in shared memory")


def forward_extension(op, radial, device, arch, family, plan, layout, *, with_bias):
    cache = getattr(op, 'weight_forward_extensions', None)
    if cache is None:
        cache = op.weight_forward_extensions = {}
    key = device, arch, radial, op.index_bits, with_bias, layout
    if key not in cache:
        emit = make_whole_group_source if family == 'aggregation' else make_path_source
        source = emit(op, radial, plan, with_bias=with_bias)
        signature = hashlib.sha256(source.encode()).hexdigest()[:12]
        native = load_cuda_extension(
            'lunatp_uvwconv_weight_' + family + '_forward_' + signature,
            source, arch=arch, use_fast_math=False, index_bits=op.index_bits,
            minimal_headers=True,
        )
        configured = native.configure(device.index)
        cache[key] = (native, configured)
    return cache[key]


@lru_cache(maxsize=128)
def dispatch_forward(op, radial, nodes, device, has_bias):
    # Remember the selected launch for recurring batch sizes. The compiled
    # extension is shared across sizes that select the same layout.
    arch = get_cuda_arch(device)
    allow_paths = allow_wide_groups = allow_retile = True
    while True:
        choices = forward_choices(op, radial, device, allow_paths=allow_paths,
                                  allow_wide_groups=allow_wide_groups, allow_retile=allow_retile,
                                  with_bias=has_bias)
        choice = next((entry for entry in choices if nodes >= entry[0]), None)
        if choice is None:
            break
        _, family, plan, layout = choice
        native, configured = forward_extension(
            op, radial, device, arch, family, plan, layout, with_bias=has_bias,
        )
        if configured:
            break
        if family == 'paths':
            allow_paths = allow_wide_groups = False
        elif plan['compact_reduction'] or plan['receivers'] == 16 or plan.get('min_ctas') == 4:
            allow_retile = False
        elif plan['receivers'] == 8:
            allow_wide_groups = False
        else:
            break
    if choice is None or not configured:
        plan, layout = receiver_plan(op, radial, device, with_bias=has_bias)
        native, _ = forward_extension(
            op, radial, device, arch, 'receiver', plan, layout, with_bias=has_bias,
        )
        return native, False
    ordered = (family == 'aggregation' and plan['receivers'] >= 8
               and nodes >= 2 * get_device_properties(device).multi_processor_count)
    return native, ordered


def run(op, x, y, phi, projection, graph, *, bias=None):
    if x.dtype != torch.float32:
        raise ValueError("UVW weight forward currently requires FP32")
    radial, nodes, edges = phi.shape[1], x.shape[0], y.shape[0]
    if not nodes or not edges or not radial or not op.meta['generated_specs']:
        return x.new_zeros((nodes, op.meta['out_dim']))

    has_bias = bias is not None
    native, ordered = dispatch_forward(op, radial, nodes, x.device, has_bias)
    node_order, split_nodes, split_shift = forward_shards(graph, edges, nodes)
    if ordered and node_order is None:
        node_order = getattr(graph, 'node_order', None)
    args = (x, y, phi, projection, graph.src, graph.dst_rowptr, node_order, split_nodes, split_shift)
    return native.forward(*args, bias) if has_bias else native.forward(*args)
