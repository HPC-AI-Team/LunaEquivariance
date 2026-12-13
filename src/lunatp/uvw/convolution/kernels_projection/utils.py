"""Shared receiver traversal and UVW weight layout."""

from ....uvu.convolution.kernels.utils import FORWARD_SPLIT_EDGES


# Use the heavy receiver prefix already prepared by LunaTPGraph. Decode the
# shards in the CTA so no per-edge table or partial output tensor is needed.
RECEIVER_ROWS = r'''
constexpr int MinShardEdges = %d;
struct ReceiverRow {
    int64_t node;
    EdgeIndex first, last;
    bool split;
};

__device__ __forceinline__ ReceiverRow receiver_row(
    const EdgeIndex* rowptr, const int32_t* node_order, int64_t task,
    int64_t nodes, int64_t split_nodes, int split_shift) {
    if (!node_order) {
        if (task >= nodes) return {-1, 0, 0, false};
        return {task, __ldg(rowptr + task), __ldg(rowptr + task + 1), false};
    }
    const int64_t parts = int64_t(1) << split_shift;
    const bool split = task < split_nodes * parts;
    const int64_t rank = split ? task >> split_shift : task - split_nodes * (parts - 1);
    if (rank >= nodes) return {-1, 0, 0, false};
    const int64_t node = __ldg(node_order + rank);
    const EdgeIndex first = __ldg(rowptr + node), last = __ldg(rowptr + node + 1);
    if (!split) return {node, first, last, false};
    const int64_t degree = int64_t(last) - first;
    const int64_t chunk = max(int64_t(MinShardEdges), (degree + parts - 1) >> split_shift);
    const int64_t offset = (task & (parts - 1)) * chunk;
    if (offset >= degree) return {node, last, last, true};
    return {node, EdgeIndex(first + offset), EdgeIndex(first + min(offset + chunk, degree)), true};
}
''' % FORWARD_SPLIT_EDGES


def forward_stats(graph):
    stats = getattr(graph, "_forward_stats", None)
    if stats is not None:
        return stats
    metadata = getattr(graph, "forward_metadata", None)
    return metadata.tolist() if metadata is not None else (0, 0)


def forward_shards(graph, edges, nodes):
    if getattr(graph, "node_order", None) is None:
        return None, 0, 0
    max_degree, split_nodes = forward_stats(graph)
    if not split_nodes or max_degree <= max(3 * FORWARD_SPLIT_EDGES, 2 * edges // nodes):
        return None, 0, 0
    # Bound the extra grid size even when a single receiver has extreme degree.
    parts = (max_degree + FORWARD_SPLIT_EDGES - 1) // FORWARD_SPLIT_EDGES
    return graph.node_order, split_nodes, min(3, (parts - 1).bit_length())


def weight_specs(meta):
    return [
        dict(spec, channels=spec["in_channels"] * spec["edge_channels"] * spec["out_channels"],
             weight_stride=1)
        for spec in meta["generated_specs"]
    ]


def channel_index(spec, axis, variable="channel"):
    outputs = spec["out_channels"]
    edges = spec["edge_channels"]
    if axis == "x":
        return f"({variable} / {edges * outputs})"
    if axis == "y":
        return f"({variable} / {outputs} % {edges})"
    if axis == "out":
        return f"({variable} % {outputs})"
    raise ValueError(f"Unknown UVW channel axis: {axis}")
