"""Build symmetric CG bases, tensor graphs, and equivalent coupling trees."""

from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from heapq import nsmallest
from itertools import accumulate, combinations, combinations_with_replacement, permutations, product
from math import comb, factorial, prod, sqrt
from typing import NamedTuple

import numpy as np
import torch
from e3nn import o3


class Input(NamedTuple):
    tensor: int
    start: int
    stop: int


class Coupling(NamedTuple):
    op: tuple
    args: tuple


def path_tree(path):
    if isinstance(path, Input):
        return dict(input=path.tensor, start=path.start, stop=path.stop)
    return dict(op=tuple(str(irrep) for irrep in path.op),
                args=tuple(path_tree(child) for child in path.args))


def reverse_work(terms):
    work = 0
    for component in {term[0] for term in terms}:
        edges, internal = set(), set()
        for output, inputs, _ in terms:
            if output == component:
                edges.update(inputs[:length] for length in range(1, len(inputs) + 1))
                internal.update(inputs[:length] for length in range(1, len(inputs)))
        work += 2 * len(edges) + len(internal) + 2
    return work


def symmetric_multiplicities(irreps, correlation):
    bound = max(irrep.l for irrep in irreps) * correlation
    counts = np.zeros((correlation + 1, 2 * bound + 1, 2), dtype=np.int64)
    counts[0, bound, 0] = 1
    for irrep in irreps:
        parity = int(irrep.p == -1)
        for magnetic in range(-irrep.l, irrep.l + 1):
            for degree in range(1, correlation + 1):
                for total in range(-bound, bound + 1):
                    previous = total - magnetic
                    if -bound <= previous <= bound:
                        for sign in range(2):
                            counts[degree, total + bound, sign] += counts[degree - 1, previous + bound, sign ^ parity]
    return {(degree, angular, parity): int(counts[degree, bound + angular, int(parity == -1)]
                                         - counts[degree, bound + angular + 1, int(parity == -1)]
                                         if angular < bound else counts[degree, bound + angular, int(parity == -1)])
            for degree in range(1, correlation + 1)
            for angular in range(bound + 1) for parity in (1, -1)}


def rational_coefficients(values, max_error=None):
    result = np.empty_like(values)
    for index in np.ndindex(values.shape):
        value = float(values[index])
        square = Fraction(value * value).limit_denominator(1 << 40)
        result[index] = np.copysign(sqrt(square.numerator / square.denominator), value)
    if max_error is not None:
        # Keep coefficients that cannot be rounded within the error budget.
        keep = np.abs(values - result) > max_error
        result[keep] = values[keep]
    return result


@lru_cache(maxsize=128)
def build_couplings(input_irreps, output_irreps, correlation, dtype_name, use_reduced_cg=False):
    if use_reduced_cg or correlation > 3:
        result = reduced_couplings(input_irreps, output_irreps, correlation, dtype_name)
        if not use_reduced_cg:
            prefix = dict(result["cg_dag"], inputs=tuple((o3.Irrep(irrep).l, o3.Irrep(irrep).p) for irrep in input_irreps),
                          outputs=tuple((o3.Irrep(irrep).l, o3.Irrep(irrep).p) for irrep in output_irreps),
                          correlation=correlation)
            projection = original_projection(prefix)
            result.update(num_paths=projection["num_paths"], path_counts=projection["path_counts"])
            result["cg_dag"]["weight_members"] = projection["weight_members"]
        return result
    return build_polynomial_couplings(input_irreps, output_irreps, correlation, dtype_name)


@lru_cache(maxsize=128)
def build_polynomial_couplings(input_irreps, output_irreps, correlation, dtype_name):
    """Contract the original ordered CG paths in the requested construction dtype."""
    inputs = tuple(o3.Irrep(irrep) for irrep in input_irreps)
    outputs = tuple(o3.Irrep(irrep) for irrep in output_irreps)
    dtype = getattr(torch, dtype_name)
    input_dim = sum(irrep.dim for irrep in inputs)

    @lru_cache(None)
    def coefficients(op, precision):
        left, right, output = op
        return o3.wigner_3j(output.l, left.l, right.l, dtype=precision, device="cpu") * output.dim ** .5

    @lru_cache(None)
    def polynomial(path, precision):
        if isinstance(path, Input):
            return tuple({(component,): 1.0} for component in range(path.start, path.stop))
        left, right = path.args
        previous = polynomial(left, precision)
        columns = sorted({indices for row in previous for indices in row})
        matrix = torch.tensor([[row.get(indices, 0.0) for indices in columns] for row in previous],
                              dtype=precision, device="cpu")
        tensor = torch.einsum("jk,ijl->ikl", matrix, coefficients(path.op, precision))
        result = tuple({} for _ in range(path.op[-1].dim))
        for component, column, right_component in tensor.nonzero().tolist():
            result[component][(*columns[column], right.start + right_component)] = tensor[component, column, right_component].item()
        return result

    first, offset = [], 0
    for irrep in inputs:
        first.append((irrep, Input(0, offset, offset + irrep.dim)))
        offset += irrep.dim
    def extend_paths(previous_paths, degree, natural, requested=None):
        paths = []
        for left, previous in previous_paths:
            offset = 0
            for right in inputs:
                for output in left * right:
                    if natural and (output.l >= 12 or output.p != (-1) ** output.l):
                        continue
                    if requested is not None and output not in requested:
                        continue
                    paths.append((output, Coupling((left, right, output),
                                                   (previous, Input(degree - 1, offset, offset + right.dim)))))
                offset += right.dim
        return tuple(sorted(paths, key=lambda item: item[0]))

    @lru_cache(None)
    def intermediate_paths(degree, natural):
        if degree == 1:
            return tuple(first)
        return extend_paths(intermediate_paths(degree - 1, natural), degree, natural)

    by_degree = {1: first}
    for degree in range(2, correlation + 1):
        natural = degree == 4
        by_degree[degree] = extend_paths(intermediate_paths(degree - 1, natural), degree, natural, outputs)

    rows, ideal_rows, paths, path_counts = [], [], [], []
    component_offset = 0
    for irrep in outputs:
        for degree in range(correlation, 0, -1):
            selected = [path for output, path in by_degree[degree] if output == irrep]
            path_counts.append(max(1, len(selected)))
            for path in selected or [None]:
                polynomials = []
                for precision in (dtype, torch.float64):
                    terms = defaultdict(float)
                    if path is not None:
                        for component, values in enumerate(polynomial(path, precision)):
                            for indices, value in values.items():
                                terms[component_offset + component, tuple(sorted(indices))] += value
                    polynomials.append({key: value for key, value in terms.items() if value != 0})
                rows.append(polynomials[0])
                ideal_rows.append(polynomials[1])
                paths.append(dict(tree=path, degree=degree, output_component=component_offset,
                                  output_components=irrep.dim, output=str(irrep)))
        component_offset += irrep.dim
    terms = tuple((component, path, indices, value)
                  for path, row in enumerate(rows) for (component, indices), value in sorted(row.items()))
    result = dict(input_dim=input_dim, num_paths=len(rows), correlation=correlation,
                  path_counts=tuple(path_counts), terms=tuple(sorted(terms)))
    columns = sorted({key for row in rows for key in row})
    original = np.array([[row.get(key, 0.0) for key in columns] for row in rows])
    ideal = np.array([[row.get(key, 0.0) for key in columns] for row in ideal_rows])
    multiplicities = symmetric_multiplicities(inputs, correlation)
    rank = sum(multiplicities.get((degree, irrep.l, irrep.p), 0)
               for irrep in outputs for degree in range(1, correlation + 1))
    if rank == 0:
        return result

    @lru_cache(None)
    def pair_info(path):
        tensor = coefficients(path.op, dtype)
        left, right = path.args
        values = defaultdict(float)
        for component, a, b in tensor.nonzero().tolist():
            values[component, tuple(sorted((left.start + a, right.start + b)))] += tensor[component, a, b].item()
        pair_terms = tuple((*key, value) for key, value in sorted(values.items()) if value != 0)
        sign = -1 if pair_terms and pair_terms[0][-1] < 0 else 1
        signature = tuple((component, indices, value * sign) for component, indices, value in pair_terms)
        return tensor, pair_terms, signature, sign

    pairs, outer_terms = [], []
    for info in paths:
        path, degree, output_offset = info["tree"], info["degree"], info["output_component"]
        outer = defaultdict(float)
        if correlation > 3:
            signature = None
            outer.update(rows[len(pairs)])
        elif path is None:
            signature = None
        elif degree == 1:
            signature = None
            for component in range(info["output_components"]):
                outer[output_offset + component, (path.start + component,)] = 1.0
        else:
            _, _, signature, sign = pair_info(path.args[0] if degree == 3 else path)
            available = {component for component, _, _ in signature}
            if degree == 2:
                for component in available:
                    outer[output_offset + component, (input_dim + component,)] = float(sign)
            else:
                tensor = coefficients(path.op, dtype)
                for component, inner, right_component in tensor.nonzero().tolist():
                    if inner in available:
                        indices = (path.args[1].start + right_component, input_dim + inner)
                        outer[output_offset + component, indices] += sign * tensor[component, inner, right_component].item()
        pairs.append(signature)
        outer_terms.append(tuple((*key, value) for key, value in sorted(outer.items()) if value != 0))

    norm = np.linalg.norm(ideal, axis=1)
    normalized = np.divide(ideal, norm[:, None], out=np.zeros_like(ideal), where=norm[:, None] != 0)
    inner_costs = {pair: reverse_work(pair) for pair in pairs if pair}
    outer_costs = [reverse_work(values) for values in outer_terms]
    orthogonal, pivots, selected_pairs = [], [], set()
    for _ in range(rank):
        q = np.array(orthogonal)
        candidates = sorted(
            (outer_costs[path] + (0 if pair in selected_pairs else inner_costs.get(pair, 0)), path)
            for path, pair in enumerate(pairs) if path not in pivots and norm[path] >= 1e-12
        )
        # The first independent path in cost order is the cheapest pivot.
        for _, path in candidates:
            residual = normalized[path].copy()
            if len(q):
                for _ in range(2):
                    residual -= q.T @ (q @ residual)
            remaining = np.linalg.norm(residual)
            if remaining > 1e-10:
                break
        else:
            if correlation > 3:
                break
            raise RuntimeError("could not construct the symmetric coupling basis")
        pivots.append(path)
        orthogonal.append(residual / remaining)
        selected_pairs.add(pairs[path])

    if not pivots:
        return result
    mapping = np.linalg.lstsq(original[pivots].T, original.T, rcond=None)[0].T
    mapping = rational_coefficients(mapping)
    residual = np.max(np.abs(original - mapping @ original[pivots]), initial=0)
    tolerance = 32 * torch.finfo(dtype).eps * max(1.0, float(np.max(np.abs(original), initial=0)))
    if residual > tolerance:
        return result

    rank = len(pivots)
    weight_paths = tuple(tuple((int(path), float(mapping[path, basis]))
                                for path in np.flatnonzero(mapping[:, basis])) for basis in range(rank))
    if correlation > 3:
        result["polynomials"] = dict(
            terms=tuple((component, basis, indices, value)
                        for basis, path in enumerate(pivots)
                        for (component, indices), value in sorted(rows[path].items())),
            compute_weight_paths=weight_paths,
        )
        return result

    selected_paths, local_blocks, consumers = [], {}, defaultdict(list)
    for basis, original_path in enumerate(pivots):
        info = paths[original_path]
        path, degree = info["tree"], info["degree"]
        selected_paths.append(dict(path=original_path, basis_path=basis, **{
            key: value for key, value in info.items() if key != "tree"}, tree=path_tree(path)))
        if degree == 1:
            continue
        pair = path.args[0] if degree == 3 else path
        tensor, pair_terms, signature, sign = pair_info(pair)
        key = repr(pair)
        consumers[signature].append((basis, original_path, key, sign))
        local_blocks[key] = dict(tree=path_tree(pair), tensor=tensor, canonical_terms=pair_terms, sign=sign)
        if degree == 3:
            local_blocks[repr(path)] = dict(tree=path_tree(path), tensor=coefficients(path.op, dtype))
    result["binary"] = dict(
        rank=rank, original_num_paths=len(paths), input_dim=input_dim,
        output_components=component_offset, selected_paths=tuple(selected_paths),
        compute_weight_paths=weight_paths,
        local_cg_blocks=local_blocks,
        pair_groups=tuple(dict(terms=signature, consumers=tuple(members))
                          for signature, members in consumers.items()),
    )
    return result


def sparse_cg_block(tensor):
    indices = tensor.nonzero().tolist()
    counts = [0] * tensor.shape[0]
    for component, _, _ in indices:
        counts[component] += 1
    return dict(
        shape=tuple(tensor.shape), output_offsets=tuple(accumulate(counts, initial=0)),
        left_components=tuple(left for _, left, _ in indices),
        right_components=tuple(right for _, _, right in indices),
        coefficients=tuple(tensor[component, left, right].item() for component, left, right in indices),
    )


def binary_cg_dag(meta):
    """Use the selected original-weight basis without expanding its angular products."""
    binary = meta["binary"]
    irreps = tuple(irrep for _, irrep in o3.Irreps(meta["irreps_in"]))
    nodes, by_tree, blocks, block_ids = [], {}, [], {}

    def key(tree):
        if "input" in tree:
            return tree["start"], tree["stop"]
        return tuple(tree["op"]), tuple(map(key, tree["args"]))

    tensors = {key(block["tree"]): block["tensor"] for block in binary["local_cg_blocks"].values()}
    offset = 0
    for index, irrep in enumerate(irreps):
        by_tree[offset, offset + irrep.dim] = len(nodes)
        nodes.append(dict(kind="input", input_start=offset, input_width=irrep.dim,
                          irrep=(irrep.l, irrep.p), irrep_dim=irrep.dim, degree=1,
                          composition=tuple(int(i == index) for i in range(len(irreps)))))
        offset += irrep.dim

    def intern(tree):
        shape = key(tree)
        if shape not in by_tree:
            op, _ = shape
            left, right = map(intern, tree["args"])
            irrep = o3.Irrep(op[-1])
            if op not in block_ids:
                block_ids[op] = len(blocks)
                blocks.append(sparse_cg_block(tensors[shape]))
            composition = tuple(a + b for a, b in zip(nodes[left]["composition"], nodes[right]["composition"], strict=True))
            by_tree[shape] = len(nodes)
            nodes.append(dict(kind="coupling", left_id=left, right_id=right, cg_id=block_ids[op],
                              irrep=(irrep.l, irrep.p), irrep_dim=irrep.dim,
                              degree=nodes[left]["degree"] + 1, composition=composition))
        return by_tree[shape]

    roots = []
    offsets = accumulate((irrep.dim for _, irrep in o3.Irreps(meta["irreps_out"])), initial=0)
    output_blocks = {offset: index for index, offset in enumerate(offsets)}
    for selected in binary["selected_paths"]:
        node = intern(selected["tree"])
        output = selected["output_component"]
        roots.append(dict(node_id=node, output_block=output_blocks[output], output_component_offset=output,
                          selected_basis_id=selected["basis_path"],
                          **{field: nodes[node][field] for field in ("degree", "composition", "irrep")}))
    return dict(nodes=tuple(nodes), roots=tuple(roots), local_cg=tuple(blocks),
                weight_members=binary["compute_weight_paths"])


def polynomial_dag(couplings):
    """Represent already contracted coefficients as a shared scalar-product CG DAG."""
    input_dim = couplings["input_dim"]
    nodes, prefixes = [], {}
    for component in range(input_dim):
        prefixes[component,] = len(nodes)
        nodes.append(dict(kind="input", input_start=component, input_width=1,
                          irrep=(0, 1), irrep_dim=1, degree=1,
                          composition=tuple(int(index == component) for index in range(input_dim))))
    members = defaultdict(list)
    for output, path, indices, coefficient in couplings["terms"]:
        indices = tuple(indices)
        for degree in range(2, len(indices) + 1):
            prefix = indices[:degree]
            if prefix not in prefixes:
                prefixes[prefix] = len(nodes)
                nodes.append(dict(kind="coupling", left_id=prefixes[prefix[:-1]],
                                  right_id=prefixes[prefix[-1],], cg_id=0,
                                  irrep=(0, 1), irrep_dim=1, degree=degree,
                                  composition=tuple(prefix.count(index) for index in range(input_dim))))
        members[output, indices].append((path, coefficient))
    roots, weight_members = [], []
    for basis, ((output, indices), paths) in enumerate(sorted(members.items())):
        roots.append(dict(node_id=prefixes[indices], degree=len(indices),
                          composition=tuple(indices.count(index) for index in range(input_dim)),
                          irrep=(0, 1), output_block=output, output_component_offset=output,
                          selected_basis_id=basis))
        weight_members.append(tuple(paths))
    local_cg = (dict(shape=(1, 1, 1), output_offsets=(0, 1), left_components=(0,),
                     right_components=(0,), coefficients=(1.,)),) if len(nodes) > input_dim else ()
    return dict(nodes=tuple(nodes), roots=tuple(roots), local_cg=local_cg,
                weight_members=tuple(weight_members))


@lru_cache(None)
def symmetric_character(angular, degree):
    bound = angular * degree
    counts = [defaultdict(int) for _ in range(degree + 1)]
    counts[0][0] = 1
    for magnetic in range(-angular, angular + 1):
        for order in range(1, degree + 1):
            for total, value in tuple(counts[order - 1].items()):
                counts[order][total + magnetic] += value
    return tuple(sorted(counts[degree].items()))


@lru_cache(None)
def composition_multiplicities(inputs, composition):
    character = {0: 1}
    parity = 1
    for (angular, sign), degree in zip(inputs, composition):
        parity *= sign ** degree
        result = defaultdict(int)
        for left, a in character.items():
            for right, b in symmetric_character(angular, degree):
                result[left + right] += a * b
        character = result
    return {(angular, parity): character.get(angular, 0) - character.get(angular + 1, 0)
            for angular in range(max(character) + 1)
            if character.get(angular, 0) != character.get(angular + 1, 0)}


def compositions(degree, width):
    if width == 1:
        yield (degree,)
    else:
        for first in range(degree + 1):
            for tail in compositions(degree - first, width - 1):
                yield (first, *tail)


@lru_cache(None)
def monomials(inputs, composition):
    offset = 0
    blocks = []
    for (angular, _), degree in zip(inputs, composition):
        width = 2 * angular + 1
        blocks.append(tuple(combinations_with_replacement(range(offset, offset + width), degree)))
        offset += width
    columns = tuple(tuple(index for piece in pieces for index in piece) for pieces in product(*blocks))
    return columns


@lru_cache(None)
def cg_tensor(left, right, output, dtype_name):
    dtype = getattr(torch, dtype_name)
    return o3.wigner_3j(output[0], left[0], right[0], dtype=dtype) * sqrt(2 * output[0] + 1)


def coupled_polynomial(previous, right_start, coefficients):
    rows = [defaultdict(float) for _ in range(coefficients.shape[0])]
    for output, left, right in coefficients.nonzero().tolist():
        coefficient = coefficients[output, left, right].item()
        raw = right_start + right
        for indices, value in previous[left].items():
            monomial = (*indices, raw)
            if indices[-1] > raw:
                monomial = tuple(sorted(monomial))
            rows[output][monomial] += coefficient * value
    return tuple({key: value for key, value in row.items() if value != 0} for row in rows)


def reduced_couplings(input_irreps, output_irreps, correlation, dtype_name):
    irreps = tuple(o3.Irrep(irrep) for irrep in input_irreps)
    outputs = tuple(o3.Irrep(irrep) for irrep in output_irreps)
    inputs = tuple((irrep.l, irrep.p) for irrep in irreps)
    largest_input = max(irrep.l for irrep in irreps)
    largest_output = max(irrep.l for irrep in outputs)
    nodes, roots = [], []
    local_cg = {}
    previous, previous_polynomials = {}, {}
    offsets, offset = [], 0
    for block, irrep in enumerate(irreps):
        offsets.append(offset)
        composition = tuple(int(index == block) for index in range(len(irreps)))
        node = len(nodes)
        nodes.append(dict(kind="input", input_start=offset, input_width=irrep.dim,
                          irrep=(irrep.l, irrep.p), irrep_dim=irrep.dim, degree=1, composition=composition))
        previous[composition] = {(irrep.l, irrep.p): [node]}
        previous_polynomials[node] = tuple({(offset + component,): 1.0} for component in range(irrep.dim))
        offset += irrep.dim
    for degree in range(1, correlation + 1):
        if degree > 1:
            current, current_polynomials = {}, {}
            for composition in compositions(degree, len(irreps)):
                last = max(index for index, count in enumerate(composition) if count)
                parent = list(composition)
                parent[last] -= 1
                parent = tuple(parent)
                expected = composition_multiplicities(inputs, composition)
                columns = monomials(inputs, composition)
                locations = {indices: index for index, indices in enumerate(columns)}
                denominator = factorial(degree)
                weights = np.array([sqrt(prod(map(factorial, Counter(indices).values())) / denominator)
                                    for indices in columns])
                candidates = defaultdict(list)
                for left, prefix_nodes in previous.get(parent, {}).items():
                    for irrep in o3.Irrep(*left) * irreps[last]:
                        output = (irrep.l, irrep.p)
                        if not expected.get(output):
                            continue
                        # Necessary triangle bound: any contributing prefix can gain at most
                        # (correlation-degree)*largest_input angular momentum afterwards.
                        if irrep.l > largest_output + (correlation - degree) * largest_input:
                            continue
                        if degree == correlation and irrep not in outputs:
                            continue
                        tensor = cg_tensor(left, inputs[last], output, "float64")
                        candidates[output].append((prefix_nodes, tensor))
                selected_by_irrep = {}
                for output, count in sorted(expected.items()):
                    irrep = o3.Irrep(*output)
                    if (irrep.l > largest_output + (correlation - degree) * largest_input
                                  or (degree == correlation and irrep not in outputs)):
                        continue
                    sources = candidates.get(output, ())
                    entries = []
                    candidate_count = sum(len(prefixes) for prefixes, _ in sources)
                    row_width = irrep.dim * len(columns)
                    residuals = np.empty((candidate_count, row_width), dtype=np.float64)
                    for prefixes, tensor in sources:
                        for prefix in prefixes:
                            polynomial = coupled_polynomial(previous_polynomials[prefix], offsets[last], tensor)
                            vector = np.zeros((irrep.dim, len(columns)), dtype=np.float64)
                            for component, row in enumerate(polynomial):
                                for indices, value in row.items():
                                    vector[component, locations[indices]] = value
                            vector *= weights
                            vector = vector.ravel()
                            norm = np.linalg.norm(vector)
                            if norm > 1e-12:
                                residuals[len(entries)] = vector / norm
                                entries.append((prefix, polynomial))
                    residuals = residuals[:len(entries)]
                    # Bound temporary arrays while preserving the full matrix-vector product.
                    block_rows = max(1, (8 * 1024 * 1024) // (row_width * residuals.itemsize))
                    block_starts = range(0, len(residuals), block_rows)
                    norms = np.empty(len(residuals))
                    selected = []
                    for index in range(count):
                        for start in block_starts:
                            end = start + block_rows
                            norms[start:end] = np.linalg.norm(residuals[start:end], axis=1)
                        maximum = float(norms.max()) if len(norms) else 0.0
                        # Roundoff-level norm ties must not change the selected CG tree.
                        tied = np.flatnonzero(norms >= maximum * (1 - 1e-12)) if maximum else []
                        pivot = int(tied[0]) if len(tied) else -1
                        remaining = float(norms[pivot]) if pivot >= 0 else 0.0
                        if remaining <= 1e-10:
                            raise RuntimeError((degree, composition, output, "rank deficit", len(selected), count, remaining))
                        prefix, polynomial = entries[pivot]
                        node = len(nodes)
                        op = (tuple(nodes[prefix]["irrep"]), inputs[last], output)
                        if op not in local_cg:
                            local_cg[op] = cg_tensor(*op, dtype_name)
                        nodes.append(dict(kind="coupling", left_id=prefix, right_id=last,
                                          irrep=output, irrep_dim=irrep.dim, degree=degree,
                                          composition=composition, op=op))
                        current_polynomials[node] = polynomial
                        selected.append(node)
                        # No subsequent pivot uses the residual after the final selection.
                        if index + 1 == count:
                            break
                        direction = residuals[pivot] / remaining
                        for _ in range(2):
                            projections = residuals @ direction
                            for start in block_starts:
                                end = start + block_rows
                                residuals[start:end] -= np.outer(projections[start:end], direction)
                    selected_by_irrep[output] = selected
                    del residuals, entries
                current[composition] = selected_by_irrep
                # Lexicographic order visits the child that increments the last occupied irrep last.
                if composition[last] > 1:
                    for prefixes in previous.pop(parent).values():
                        for prefix in prefixes:
                            del previous_polynomials[prefix]
            previous, previous_polynomials = current, current_polynomials
        for composition, by_irrep in previous.items():
            for output_block, output in enumerate(outputs):
                for node in by_irrep.get((output.l, output.p), []):
                    roots.append(dict(node_id=node, degree=degree, composition=composition,
                                      irrep=(output.l, output.p), output_block=output_block))
    # Match the public output-block then descending-degree weight grouping.
    roots.sort(key=lambda root: (root["output_block"], -root["degree"], root["composition"], root["node_id"]))
    output_offsets, offset = [], 0
    for output in outputs:
        output_offsets.append(offset)
        offset += output.dim
    for basis, root in enumerate(roots):
        root.update(selected_basis_id=basis, output_component_offset=output_offsets[root["output_block"]])
    cg_ids = {op: index for index, op in enumerate(local_cg)}
    local_records = tuple(sparse_cg_block(tensor) for tensor in local_cg.values())
    for node in nodes:
        if node["kind"] == "coupling":
            node["cg_id"] = cg_ids[node.pop("op")]
    path_counts = tuple(sum(root["degree"] == degree and root["output_block"] == block for root in roots)
                        for block, _ in enumerate(outputs) for degree in range(correlation, 0, -1))
    return dict(
        input_dim=sum(irrep.dim for irrep in irreps), num_paths=len(roots), correlation=correlation,
        path_counts=path_counts, terms=(),
        cg_dag=dict(nodes=tuple(nodes), roots=tuple(roots), local_cg=tuple(local_records),
                    weight_members=tuple(((basis, 1.0),) for basis in range(len(roots)))),
    )


def original_projection(prefix):
    nodes, roots = prefix["nodes"], prefix["roots"]
    inputs = prefix["inputs"]
    outputs = prefix["outputs"]
    correlation = prefix["correlation"]
    largest_input = max(angular for angular, _ in inputs)
    largest_output = max(angular for angular, _ in outputs)
    groups = defaultdict(list)
    for node_id, node in enumerate(nodes):
        groups[node["degree"], tuple(node["composition"]), tuple(node["irrep"])].append(node_id)
    polynomials, matrices, tables = {}, {}, {}
    offsets = [node["input_start"] for node in nodes if node["kind"] == "input"]

    def polynomial(node_id):
        if node_id not in polynomials:
            node = nodes[node_id]
            if node["kind"] == "input":
                polynomials[node_id] = tuple({(node["input_start"] + component,): 1.0}
                                            for component in range(node["input_width"]))
            else:
                left = node["left_id"]
                right = node["right_id"]
                tensor = cg_tensor(tuple(nodes[left]["irrep"]), tuple(nodes[right]["irrep"]), tuple(node["irrep"]), "float64")
                polynomials[node_id] = coupled_polynomial(polynomial(left), nodes[right]["input_start"], tensor)
        return polynomials[node_id]

    def matrix(key):
        if key not in matrices:
            degree, composition, output = key
            columns = monomials(inputs, composition)
            locations = {indices: column for column, indices in enumerate(columns)}
            value = np.zeros((len(groups[key]), (2 * output[0] + 1) * len(columns)))
            for row, node_id in enumerate(groups[key]):
                for component, entries in enumerate(polynomial(node_id)):
                    for indices, coefficient in entries.items():
                        value[row, component * len(columns) + locations[indices]] = coefficient
            matrices[key] = value, locations
        return matrices[key]

    def multiplication(key, right, output):
        table_key = (key, right, output)
        if table_key not in tables:
            degree, composition, left = key
            child = list(composition)
            child[right] += 1
            child_key = degree + 1, tuple(child), output
            if not groups[child_key]:
                tables[table_key] = None
                return None
            target, locations = matrix(child_key)
            source = np.zeros((len(groups[key]), target.shape[1]))
            tensor = cg_tensor(left, inputs[right], output, "float64")
            for row, node_id in enumerate(groups[key]):
                candidate = coupled_polynomial(polynomial(node_id), offsets[right], tensor)
                for component, entries in enumerate(candidate):
                    for indices, coefficient in entries.items():
                        source[row, component * len(locations) + locations[indices]] = coefficient
            transform = rational_coefficients(np.linalg.lstsq(target.T, source.T, rcond=None)[0].T, max_error=1e-10)
            error = float(np.max(np.abs(source - transform @ target), initial=0))
            if error > 1e-10:
                raise RuntimeError(("prefix multiplication span failure", table_key, error))
            tables[table_key] = transform
        return tables[table_key]

    output_records = {}
    for natural, maximum in ((False, correlation), (True, 4)):
        if natural and correlation < 4:
            continue
        previous = [(tuple(node["irrep"]), tuple(node["composition"]), np.ones(1))
                    for node in nodes if node["kind"] == "input"]
        if not natural:
            output_records[1] = previous
        for degree in range(2, maximum + 1):
            current = []
            for left, composition, coefficients in previous:
                parent = degree - 1, composition, left
                for right, input_irrep in enumerate(inputs):
                    child = list(composition)
                    child[right] += 1
                    child = tuple(child)
                    for irrep in o3.Irrep(*left) * o3.Irrep(*input_irrep):
                        output = irrep.l, irrep.p
                        if natural and (irrep.l >= 12 or irrep.p != (-1) ** irrep.l):
                            continue
                        if irrep.l > largest_output + (correlation - degree) * largest_input:
                            continue
                        if degree == correlation and output not in outputs:
                            continue
                        transform = multiplication(parent, right, output) if coefficients is not None else None
                        value = rational_coefficients(coefficients @ transform, max_error=1e-10) if transform is not None else None
                        current.append((output, child, value))
            current.sort(key=lambda record: o3.Irrep(*record[0]))
            previous = current
            if not natural or degree == 4:
                output_records[degree] = current
    weight_members = [[] for _ in roots]
    root_basis = {(root["output_block"], root["node_id"]): root["selected_basis_id"] for root in roots}
    counts, paths = [], 0
    for output_block, output in enumerate(outputs):
        for degree in range(correlation, 0, -1):
            selected = [record for record in output_records[degree] if record[0] == output]
            counts.append(max(1, len(selected)))
            for _, composition, coefficients in selected:
                key = degree, composition, output
                if coefficients is not None:
                    for node_id, coefficient in zip(groups[key], coefficients, strict=True):
                        if coefficient != 0:
                            weight_members[root_basis[output_block, node_id]].append((paths, float(coefficient)))
                paths += 1
            if not selected:
                paths += 1
    return dict(path_counts=tuple(counts), num_paths=paths,
                weight_members=tuple(tuple(members) for members in weight_members))


def cg_left_spine(nodes, index):
    """Yield the coupled left spine and its terminal input."""
    while True:
        yield index
        node = nodes[index]
        if node["kind"] == "input":
            return
        index = node["left_id"]


def reachable_cg_spines(nodes, roots):
    reachable = set()
    for root in roots:
        for index in cg_left_spine(nodes, root["node_id"]):
            if index in reachable:
                break
            reachable.add(index)
    return reachable


class RightPair(NamedTuple):
    offset: int
    left: int
    right: int
    block: dict
    limit: int


class Recoupled(NamedTuple):
    graph: dict
    factors: dict
    limits: dict
    weights: list
    pairs: list
    edge_counts: tuple


@lru_cache(None)
def cg_coefficients(out, left, right):
    values = o3.wigner_3j(out, left, right, dtype=torch.float64, device="cpu")
    return values.numpy() * sqrt(2 * out + 1)


def row_offsets(block):
    return zip(block["output_offsets"][:-1], block["output_offsets"][1:], strict=True)


def dense_block(block):
    values = np.zeros(block["shape"])
    for row, (begin, end) in enumerate(row_offsets(block)):
        values[row, block["left_components"][begin:end], block["right_components"][begin:end]] = \
            block["coefficients"][begin:end]
    return values


def terminal_projection(a, b, c, out, first, last, repeated):
    old = np.einsum("ork,rij->oijk", dense_block(last), dense_block(first), optimize=True)
    if repeated:
        old = 0.5 * (old + old.swapaxes(-1, -2))
    reconstructed = np.zeros_like(old)
    result = []
    for q in range(max(abs(b - c), abs(a - out)), min(b + c, a + out) + 1):
        if repeated and q % 2:
            continue
        new = np.einsum("ois,sjk->oijk", cg_coefficients(out, a, q), cg_coefficients(q, b, c), optimize=True)
        coefficient = float(np.vdot(old, new) / np.vdot(new, new))
        if abs(coefficient) > 1e-7:
            result.append((q, coefficient))
            reconstructed += coefficient * new
    error = np.linalg.norm(old - reconstructed) / max(1., np.linalg.norm(old))
    return result if error < 5e-7 else ()


def coupling_block(out, left, right):
    values = cg_coefficients(out, left, right)
    rows, lhs, rhs = np.nonzero(np.abs(values) > 1e-12)
    counts = np.bincount(rows, minlength=values.shape[0])
    offsets = np.concatenate(([0], np.cumsum(counts)))
    return dict(shape=values.shape, output_offsets=tuple(offsets.tolist()),
                left_components=tuple(lhs.tolist()), right_components=tuple(rhs.tolist()),
                coefficients=tuple(values[rows, lhs, rhs].tolist()))


def reuse_primitive_prefixes(graph, limits, channel_tile, coefficient_dtype="float64", *, tail_only=False):
    """Share cheaper left prefixes when a rotation preserves one CG polynomial.

    For a coupled tail, keep its existing left subtree and rotate the last two inputs.
    """
    nodes, blocks, roots = (list(graph[key]) for key in ("nodes", "local_cg", "roots"))
    prefixes = defaultdict(list)
    support = defaultdict(Counter)
    candidates = []
    exact_tolerance = 2e-13
    tolerance = max(exact_tolerance, 2 * np.finfo(coefficient_dtype).eps)

    @lru_cache(None)
    def dense(block):
        return dense_block(blocks[block])

    @lru_cache(None)
    def rotate(first, last, order, widths):
        tensor = np.einsum("omk,mij->oijk", dense(last), dense(first), optimize=True)
        tensor = tensor.transpose(0, *(i + 1 for i in order))
        norm = np.linalg.norm(tensor)
        if not norm:
            return None
        out = tensor.shape[0] // 2
        a, b, c = (widths[i] // 2 for i in order)
        lower, upper = max(abs(a - b), abs(out - c)), min(a + b, out + c)
        for mid in range(lower, upper + 1):
            values = np.einsum("omk,mij->oijk", cg_coefficients(out, mid, c), cg_coefficients(mid, a, b), optimize=True)
            divisor = np.vdot(values, values)
            if divisor:
                scale = float(np.vdot(values, tensor) / divisor)
                if np.linalg.norm(tensor - scale * values) <= tolerance * norm:
                    return mid, scale
        return None

    @lru_cache(None)
    def prefix(left, right, mid):
        width = 2 * mid + 1
        key = left, right, width
        block = coupling_block(mid, nodes[left]["irrep_dim"] // 2, nodes[right]["irrep_dim"] // 2)
        values = dense_block(block)
        for index in prefixes[key]:
            existing = dense(nodes[index]["cg_id"])
            if (np.array_equal(existing, values) or tolerance > exact_tolerance
                    and np.linalg.norm(existing - values) <= tolerance * np.linalg.norm(values)):
                return index
        index = len(nodes)
        nodes.append(dict(kind="coupling", left_id=left, right_id=right, irrep_dim=width,
                          cg_id=len(blocks), degree=nodes[left].get("degree", 1) + 1))
        blocks.append(block)
        return index

    def work(index):
        return len(blocks[nodes[index]["cg_id"]]["coefficients"])

    for index, node in enumerate(nodes):
        if (node["kind"] != "input" and nodes[node["right_id"]]["kind"] == "input"
                and (tail_only or nodes[node["left_id"]]["kind"] == "input")):
            prefixes[node["left_id"], node["right_id"], node["irrep_dim"]].append(index)
    for position, root in enumerate(roots):
        index = root["node_id"]
        node = nodes[index]
        limit = (limits[root["selected_basis_id"]] + channel_tile - 1) // channel_tile
        if node["kind"] == "input":
            continue
        left = nodes[node["left_id"]]
        if left["kind"] == "input":
            support[index][limit] += 1
            continue
        raw = left["left_id"], left["right_id"], node["right_id"]
        coupled = nodes[raw[0]]["kind"] != "input"
        if coupled != tail_only or any(nodes[i]["kind"] != "input" for i in raw[1:]):
            for ancestor in reachable_cg_spines(nodes, (root,)):
                support[ancestor][limit] += 1
            continue
        for ancestor in cg_left_spine(nodes, node["left_id"]):
            support[ancestor][limit] += 1
        widths = tuple(nodes[i]["irrep_dim"] for i in raw)
        options = []
        orders = ((0, 2, 1),) if coupled else permutations(range(3))
        for order in orders:
            a, b, c = (raw[i] for i in order)
            if order[-1] == 2 or (not coupled and a > b):
                continue
            if result := rotate(left["cg_id"], node["cg_id"], order, widths):
                mid, scale = result
                block = coupling_block(node["irrep_dim"] // 2, mid, nodes[c]["irrep_dim"] // 2)
                options.append((prefix(a, b, mid), c, scale, block))
        if options:
            candidates.append((-work(node["left_id"]) * limit, position, limit, options))

    changed = False
    for _, position, limit, options in sorted(candidates):
        root = roots[position]
        node = nodes[root["node_id"]]
        old = node["left_id"]
        users = support[old]
        previous = max(users)
        # Retire part of the old coupled prefix's live channel window.
        if tail_only and (limit != previous or users[limit] != 1):
            continue
        users[limit] -= 1
        if not users[limit]:
            del users[limit]
        old_work = work(root["node_id"]) * limit + work(old) * (previous - max(users, default=0))

        def added(option):
            index, _, _, block = option
            return len(block["coefficients"]) * limit + work(index) * max(0, limit - max(support[index], default=0))

        selected = min(options, key=added)
        if added(selected) >= old_work:
            users[limit] += 1
            continue
        index, right, scale, block = selected
        support[index][limit] += 1
        blocks.append(dict(block, coefficients=tuple(scale * value for value in block["coefficients"])))
        nodes.append(dict(node, left_id=index, right_id=right, cg_id=len(blocks) - 1))
        roots[position] = dict(root, node_id=len(nodes) - 1)
        changed = True
    return dict(graph, nodes=nodes, roots=roots, local_cg=blocks) if changed else graph


def recouple_terminals(graph, factors, limits, input_components, *, minimum_degree=4, work_budget=80):
    """Apply the change of basis when shared right pairs reduce weighted CG work."""
    original, roots, local = (graph[k] for k in ("nodes", "roots", "local_cg"))
    nodes, blocks = list(original), list(local)
    degree = []
    for node in nodes:
        degree.append(1 if node["kind"] == "input" else degree[node["left_id"]] + 1)

    def angular(index):
        return nodes[index]["irrep_dim"] // 2

    @lru_cache(None)
    def projection(a, b, c, mid, out, first, last, repeated):
        return terminal_projection(a, b, c, out, blocks[first], blocks[last], repeated)

    @lru_cache(None)
    def new_block(out, left, right):
        index = len(blocks)
        blocks.append(coupling_block(out, left, right))
        return index

    pair_nodes, pair_widths, pair_blocks = {}, defaultdict(int), {}
    joined = {}
    original_roots, transformed = [], defaultdict(list)
    kept, prior = defaultdict(int), defaultdict(int)
    next_slot = input_components

    def visit(index, limit, visited):
        while index is not None and visited[index] < limit:
            visited[index] = limit
            index = nodes[index].get("left_id")

    def weighted_work(visited):
        return sum(len(blocks[nodes[index]["cg_id"]]["coefficients"]) * limit
                   for index, limit in visited.items() if "cg_id" in nodes[index])

    for root in roots:
        basis = root["selected_basis_id"]
        node_id = root["node_id"]
        node = nodes[node_id]
        limit = limits[basis]
        visit(node_id, limit, prior)
        coeffs = ()
        if degree[node_id] >= minimum_degree:
            mid_id = node["left_id"]
            mid = nodes[mid_id]
            a, b, c = mid["left_id"], mid["right_id"], node["right_id"]
            coeffs = projection(angular(a), angular(b), angular(c), angular(mid_id), angular(node_id),
                                mid["cg_id"], node["cg_id"], b == c)
        if not coeffs:
            original_roots.append(root)
            visit(node_id, limit, kept)
            continue
        scalar_indices, scalar_coefficient = factors[basis]
        for q, coefficient in coeffs:
            lo, hi = sorted((b, c))
            pair = (lo, hi, q)
            if pair not in pair_nodes:
                pair_nodes[pair] = len(nodes)
                nodes.append(dict(kind="input", input_start=next_slot, irrep_dim=2 * q + 1))
                next_slot += 2 * q + 1
                pair_blocks[pair] = new_block(q, angular(lo), angular(hi))
            pair_widths[pair] = max(pair_widths[pair], limit)
            output = angular(node_id)
            key = (a, pair, output)
            target = joined.get(key)
            if target is None:
                target = joined[key] = len(nodes)
                nodes.append(dict(kind="coupling", left_id=a, right_id=pair_nodes[pair],
                                  irrep_dim=2 * output + 1, cg_id=new_block(output, angular(a), q)))
            phase = -1 if b > c and (angular(b) + angular(c) - q) % 2 else 1
            signature = (target, root["output_component_offset"], tuple(sorted(scalar_indices)))
            transformed[signature].append((basis, scalar_coefficient * coefficient * phase))
            visit(target, limit, kept)

    before = weighted_work(prior)
    after = weighted_work(kept) + sum(len(blocks[pair_blocks[key]]["coefficients"]) * limit
                                      for key, limit in pair_widths.items())
    if not pair_nodes or after * 100 >= before * work_budget:
        return None

    new_roots, weights, new_limits, new_factors = [], [], {}, {}

    def add(root, members, factor):
        index = len(new_roots)
        new_roots.append(dict(root, selected_basis_id=index))
        weights.append(tuple(members))
        new_limits[index] = max(limits[old] for old, _ in members)
        new_factors[index] = factor

    for root in original_roots:
        basis = root["selected_basis_id"]
        add(root, ((basis, 1.),), factors[basis])
    for (target, out, raw), members in transformed.items():
        add(dict(node_id=target, output_component_offset=out), members, (raw, 1.))
    pairs = [
        RightPair(nodes[index]["input_start"] - input_components, nodes[left]["input_start"],
                  nodes[right]["input_start"], blocks[pair_blocks[left, right, q]], pair_widths[left, right, q])
        for (left, right, q), index in pair_nodes.items()
    ]
    return Recoupled(dict(graph, nodes=nodes, roots=new_roots, local_cg=blocks),
                     new_factors, new_limits, weights, pairs, (before, after))


def choose_cohort(default, matrix, target, costs, available, dependencies, work, nodes,
                  power, cap, prune, choose):
    rank = target.shape[1]
    if default is None or rank < 2:
        return default

    siblings, anchors = defaultdict(list), {}
    for index, node in enumerate(available):
        item = nodes[node]
        if item['kind'] == 'input':
            continue
        left, right = item['left_id'], item['right_id']
        block = item['cg_id']
        anchors[index] = ((0, right, block), (1, left, block))
        for anchor in anchors[index]:
            siblings[anchor].append(index)
    options = sorted({tuple(indices) for indices in siblings.values() if len(indices) >= 2},
                     key=lambda indices: (-len(indices), indices))
    if not options:
        return default
    required = [frozenset(dependencies(node)) for node in available]

    def score(selected, coefficients):
        projection_edges = int(np.count_nonzero(np.abs(coefficients) > 1.e-9))
        topology = set().union(*(required[i] for i in selected))
        ancestor_nodes = set().union(*(required[i] - {available[i]} for i in selected))
        families = defaultdict(list)
        for i in selected:
            if available[i] not in ancestor_nodes:
                for anchor in anchors.get(i, ()):
                    families[anchor].append(i)
        proposals = []
        for (side, _, _), members in families.items():
            if len(members) < 2:
                continue
            node = available[members[0]]
            item = nodes[node]
            varying = item['left_id'] if side == 0 else item['right_id']
            combine_width = nodes[varying]['irrep_dim']
            contraction = work(node) + item['irrep_dim']
            saving = (len(members) - 1) * contraction - len(members) * combine_width
            if saving > 0:
                proposals.append((saving, members))
        used = set()
        reduction = 0
        for saving, members in sorted(proposals, reverse=True):
            if not used.intersection(members):
                used.update(members)
                reduction += saving
        total = sum(work(node) for node in topology) - reduction + projection_edges / 4
        return total, sum(costs[i] for i in selected), projection_edges

    candidates = set(options)
    # Consider a small set of two-family unions when neither family spans the space alone.
    for first, second in combinations(options[:8], 2):
        candidates.add(tuple(sorted(set(first) | set(second))))
    best = default
    objective = score(*default)
    for indices in sorted(candidates):
        if len(indices) < rank:
            continue
        trial = choose(matrix[:, indices], target, [costs[i] for i in indices], rank, power, cap, prune)
        if trial is None:
            continue
        selected, coefficients = trial
        selection = tuple(indices[i] for i in selected)
        candidate = score(selection, coefficients)
        if candidate < objective:
            objective = candidate
            best = selection, coefficients
    return best


def select_basis(plan, original, factors, limits, input_components, *, cost_power=0.30, cost_cap=16, alternatives=None,
                 account_alternative_uses=False, prune_roundoff=False, terminal_cohorts=False,
                 reconstruction_tolerance=3e-7):
    return select_bases(
        plan, original, factors, limits, input_components, cost_powers=(cost_power,), cost_cap=cost_cap,
        alternatives=alternatives, account_alternative_uses=account_alternative_uses,
        prune_roundoff=prune_roundoff, terminal_cohorts=terminal_cohorts,
        reconstruction_tolerance=reconstruction_tolerance,
    )[0]


def select_bases(plan, original, factors, limits, input_components, *, cost_powers, cost_cap=16,
                 alternatives=None, account_alternative_uses=False, prune_roundoff=False, terminal_cohorts=False,
                 reconstruction_tolerance=3e-7, raw_tile=0):
    """Share the exact polynomial samples across independent cost choices."""
    select, release = prepare_basis_selection(
        plan, original, factors, limits, input_components,
        cost_cap=cost_cap, alternatives=alternatives, account_alternative_uses=account_alternative_uses,
        prune_roundoff=prune_roundoff, terminal_cohorts=terminal_cohorts,
        reconstruction_tolerance=reconstruction_tolerance, raw_tile=raw_tile,
    )
    try:
        return select(cost_powers)
    finally:
        release()


def prepare_basis_selection(plan, original, factors, limits, input_components, *, cost_cap=16,
                            alternatives=None, account_alternative_uses=False, prune_roundoff=False,
                            terminal_cohorts=False, reconstruction_tolerance=3e-7, raw_tile=0):
    """Prepare shared polynomial evaluations for one candidate family."""
    original_roots = {root["selected_basis_id"]: root for root in original["roots"]}
    old_groups = defaultdict(list)
    new_groups = defaultdict(list)

    def signature(basis):
        root = original_roots[basis]
        return root["composition"], root["output_component_offset"], tuple(sorted(factors[basis][0]))

    for basis in original_roots:
        old_groups[signature(basis)].append(basis)
    for basis, row in enumerate(plan.weights):
        new_groups[signature(row[0][0])].append(basis)
    maximum = max(map(len, old_groups.values()))
    count = min(maximum * 4 + 8, 512)
    raw = np.random.default_rng(27123).standard_normal((2 * count, input_components))
    nodes, blocks = plan.graph["nodes"], plan.graph["local_cg"]
    pairs = {input_components + pair.offset: pair for pair in plan.pairs}

    def contract(lhs, rhs, block):
        offsets = block["output_offsets"]
        coefficients = np.asarray(block["coefficients"])
        left = np.asarray(block["left_components"])
        right = np.asarray(block["right_components"])
        result = np.zeros((len(raw), len(offsets) - 1))
        if len(coefficients):
            products = lhs[:, left] * rhs[:, right] * coefficients
            for i, (begin, end) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
                if begin < end:
                    result[:, i] = products[:, begin:end].sum(axis=1)
        return result

    @lru_cache(None)
    def evaluate(index):
        node = nodes[index]
        if node["kind"] == "input":
            start, width = node["input_start"], node["irrep_dim"]
            pair = pairs.get(start)
            if pair is not None:
                _, left, right = pair.block["shape"]
                return contract(raw[:, pair.left:pair.left + left], raw[:, pair.right:pair.right + right], pair.block)
            return raw[:, start:start + width]
        return contract(evaluate(node["left_id"]), evaluate(node["right_id"]), blocks[node["cg_id"]])

    @lru_cache(None)
    def dependencies(index):
        node = nodes[index]
        if node["kind"] == "input":
            return frozenset((index,)) if node["input_start"] in pairs else frozenset()
        return frozenset((index,)) | dependencies(node["left_id"]) | dependencies(node["right_id"])

    def work(index):
        node = nodes[index]
        block = pairs[node["input_start"]].block if node["kind"] == "input" else blocks[node["cg_id"]]
        return len(block["coefficients"])

    candidate_roots = plan.graph["roots"]
    all_uses = Counter(index for root in candidate_roots for index in dependencies(root["node_id"]))
    if account_alternative_uses:
        for key, options in (alternatives or {}).items():
            if options:
                share = len(old_groups[key]) / len(options)
                for node in options:
                    for index in dependencies(node):
                        all_uses[index] += share

    def choose(matrix, target, costs, rank, cost_power, cost_cap, prune_roundoff):
        return choose_basis(matrix, target, costs, rank, cost_power, cost_cap, prune_roundoff,
                       reconstruction_tolerance=reconstruction_tolerance)

    @lru_cache(None)
    def raw_resources(index):
        from .kernels.cg_emit import factored_row, raw_product_resources

        node = nodes[index]
        if node["kind"] == "input":
            pair = pairs[node["input_start"]]
            left, right, block = pair.left, pair.right, pair.block
            raw_pair = max(left, right) < input_components
        else:
            block = blocks[node["cg_id"]]
            lhs, rhs = (nodes[node[key]] for key in ("left_id", "right_id"))
            raw_pair = lhs["kind"] == rhs["kind"] == "input" and max(lhs["input_start"], rhs["input_start"]) < input_components
            if raw_pair:
                left, right = lhs["input_start"], rhs["input_start"]
        edges = tuple((a, b, f"Element({c:.17g})") for a, b, c in zip(
            block["left_components"], block["right_components"], block["coefficients"], strict=True))
        rows = [edges[a:b] for a, b in zip(block["output_offsets"][:-1], block["output_offsets"][1:], strict=True)]
        if raw_pair:
            linear, products = raw_product_resources(left, right, *block["shape"][1:], rows)
            return {("node", index): linear, **{("product", key): cost for key, cost in products.items()}}
        lines = (line for terms in rows for line in factored_row("out", terms, 0, 0, str, str, factor_operands=True))
        return {("node", index): sum(line.count("fma(") + line.count(" * ") + line.count(" + ") for line in lines)}

    @lru_cache(None)
    def path_resources(index):
        return {key: price for dep in dependencies(index) for key, price in raw_resources(dep).items()}

    def refine_raw_basis(selection, groups, append):
        """Reprice each polynomial family against raw products retained by other families."""
        roots, weights, output_factors, _, _ = selection
        initial = defaultdict(list)
        for root, row in zip(roots, weights, strict=True):
            initial[signature(row[0][0])].append((root["node_id"], row, output_factors[root["selected_basis_id"]]))

        prices, coverage = {}, defaultdict(Counter)

        def option(items):
            support, projection = {}, 0
            for index, row, _ in items:
                tiles = (max(limits[basis] for basis, _ in row) + raw_tile - 1) // raw_tile
                for key, price in path_resources(index).items():
                    prices[key] = price
                    support[key] = max(support.get(key, 0), tiles)
                projection += (len(row) - (row == ((row[0][0], 1.),))) * tiles
            return items, support, projection

        def update(item, delta):
            for key, tiles in item[1].items():
                coverage[key][tiles] += delta
                if not coverage[key][tiles]:
                    del coverage[key][tiles]

        def missing(key, tiles):
            return prices[key] * max(0, tiles - max(coverage[key], default=0))

        def marginal(item):
            return item[2] + sum(missing(key, tiles) for key, tiles in item[1].items())

        options = []
        for key, sources, available, matrix, target in groups:
            opts = [option(initial[key])]
            if matrix is not None:
                for indices, coefficients in basis_options(matrix, target, len(sources), reconstruction_tolerance):
                    rows = []
                    for index, row in zip(indices, coefficients, strict=True):
                        members = tuple((basis, float(c)) for basis, c in zip(sources, row, strict=True) if c)
                        if members:
                            rows.append((available[index], members, (key[2], 1.)))
                    if len(rows) == len(sources):
                        item = option(rows)
                        if not any(previous[1:] == item[1:] for previous in opts):
                            opts.append(item)
            options.append(opts)
        selected = [items[0] for items in options]
        for item in selected:
            update(item, 1)
        for _ in range(10):
            changed = False
            for i, opts in enumerate(options):
                if len(opts) == 1:
                    continue
                old = selected[i]
                update(old, -1)
                best = min(opts, key=marginal)
                if marginal(best) < marginal(old):
                    selected[i], changed = best, True
                update(selected[i], 1)
            if not changed:
                break

        output = [], [], {}, {}, set()
        for (key, *_), item in zip(groups, selected, strict=True):
            for index, row, scalar in item[0]:
                append(output, index, key[1], row, scalar)
        return output

    def select(cost_powers):
        selections = [([], [], {}, {}, set()) for _ in cost_powers]
        groups = []

        def append(selection, node, out, row, scalar):
            roots, weights, output_factors, output_limits, retained = selection
            number = len(roots)
            roots.append(dict(node_id=node, output_component_offset=out, selected_basis_id=number))
            weights.append(tuple(row))
            output_factors[number] = scalar
            output_limits[number] = max(limits[i] for i, _ in row)
            retained.update(dependencies(node))

        for key, sources in old_groups.items():
            _, output, scalar = key
            ns = new_groups[key]
            old = [original_roots[i]["node_id"] for i in sources]
            extra = (alternatives or {}).get(key, ())
            available = list(dict.fromkeys([candidate_roots[i]["node_id"] for i in ns] + old + list(extra)))
            matrix = target = None
            if len(available) > len(old):
                vectors = [evaluate(i).ravel() for i in available]
                origin = [evaluate(i).ravel() * factors[b][1] for i, b in zip(old, sources, strict=True)]
                matrix, target = np.column_stack(vectors), np.column_stack(origin)
            if raw_tile:
                if matrix is not None and comb(len(available), len(sources)) <= 250:
                    groups.append((key, sources, available, matrix, target))
                else:
                    groups.append((key, sources, available, None, None))

            for cost_power, selection in zip(cost_powers, selections, strict=True):
                result = None
                if matrix is not None:
                    retained = selection[-1]
                    costs = [sum(work(i) / max(1, all_uses[i]) for i in dependencies(node) - retained)
                             for node in available]
                    result = choose(matrix, target, costs, len(old), cost_power, cost_cap, prune_roundoff)
                    if result is None and extra:
                        result = choose(matrix, target, costs, len(old), cost_power * 0.25, cost_cap, prune_roundoff)
                    if terminal_cohorts and all(limits[basis] == limits[sources[0]] for basis in sources):

                        result = choose_cohort(result, matrix, target, costs, available, dependencies, work, nodes,
                                               cost_power, cost_cap, prune_roundoff, choose)
                if result is None:
                    for i in ns:
                        append(selection, candidate_roots[i]["node_id"], output, plan.weights[i], plan.factors[i])
                    continue
                indices, coefficients = result
                for i, row in zip(indices, coefficients, strict=True):
                    members = [(basis, float(c)) for basis, c in zip(sources, row, strict=True) if abs(c) >= 1e-9]
                    if members:
                        append(selection, available[i], output, members, (scalar, 1.))

        if raw_tile:
            selections += [refine_raw_basis(selection, groups, append) for selection in selections]
        return tuple(
            plan._replace(graph=dict(plan.graph, roots=roots), factors=factors, limits=limits, weights=weights)
            for roots, weights, factors, limits, _ in selections
        )

    return select, evaluate.cache_clear


def basis_options(matrix, target, rank, reconstruction_tolerance):
    """Enumerate a bounded small polynomial space using the same held-out rank checks."""
    boundary = matrix.shape[0] // 2
    train, test = matrix[:boundary], matrix[boundary:]
    tolerance = reconstruction_tolerance * np.maximum(np.linalg.norm(target[boundary:], axis=0), 1e-40)
    for indices in combinations(range(matrix.shape[1]), rank):
        coefficients, _, effective, singular = np.linalg.lstsq(train[:, indices], target[:boundary], rcond=None)
        if effective != rank or singular[0] > 150 * singular[-1]:
            continue
        coefficients = np.where(abs(coefficients) >= 1e-9, coefficients, 0)
        if np.all(np.linalg.norm(test[:, indices] @ coefficients - target[boundary:], axis=0) <= tolerance):
            yield indices, coefficients


def choose_basis(matrix, target, costs, rank, cost_power, cost_cap, prune_roundoff, *, reconstruction_tolerance=3e-7):
    boundary = matrix.shape[0] // 2
    train, test = matrix[:boundary], matrix[boundary:]
    norms = np.linalg.norm(train, axis=0)
    residual = train / np.maximum(norms, 1e-100)
    penalty = np.maximum(1, np.asarray(costs))
    penalty = np.minimum(penalty / penalty.min(), cost_cap) ** cost_power
    selected = []
    for _ in range(rank):
        magnitude = np.linalg.norm(residual, axis=0)
        magnitude[selected] = 0
        basis = int(np.argmax(magnitude / penalty))
        if magnitude[basis] < 1e-7:
            return None
        direction = residual[:, basis] / magnitude[basis]
        residual -= np.outer(direction, direction @ residual)
        selected.append(basis)
    primary = train[:, selected]
    coefficients, _, effective_rank, singular = np.linalg.lstsq(primary, target[:boundary], rcond=None)
    if effective_rank != rank or singular[0] > 150 * singular[-1]:
        return None
    heldout_basis = test[:, selected]
    heldout_target = target[boundary:]
    tolerance = reconstruction_tolerance * np.maximum(np.linalg.norm(heldout_target, axis=0), 1e-40)
    tested = (coefficients if reconstruction_tolerance == 3e-7 else
              np.where(abs(coefficients) >= 1e-9, coefficients, 0))
    disagreement = np.linalg.norm(heldout_basis @ tested - heldout_target, axis=0)
    if not np.all(disagreement <= tolerance):
        return None

    if not prune_roundoff:
        return selected, coefficients

    # Drop numerically zero projection entries only when the resulting column
    # still spans the original path within the same reconstruction tolerance.
    sparse = np.where(abs(coefficients) >= np.finfo(np.float32).eps, coefficients, 0)
    sparse_error = np.linalg.norm(heldout_basis @ sparse - heldout_target, axis=0)
    keep_sparse = (sparse_error <= tolerance) & np.any(sparse != 0, axis=0)
    coefficients[:, keep_sparse] = sparse[:, keep_sparse]
    return selected, coefficients


def compact_right_pairs(graph, pairs, input_components):
    nodes = graph["nodes"]
    reachable = set()
    pending = [root["node_id"] for root in graph["roots"]]
    while pending:
        index = pending.pop()
        if index in reachable:
            continue
        reachable.add(index)
        node = nodes[index]
        if node["kind"] != "input":
            pending.extend((node["left_id"], node["right_id"]))
    offsets = {nodes[index]["input_start"] for index in reachable if nodes[index]["kind"] == "input"}
    compact, mapping, width = [], {}, 0
    for pair in pairs:
        original = input_components + pair.offset
        if original in offsets:
            mapping[original] = input_components + width
            compact.append(pair._replace(offset=width))
            width += pair.block["shape"][0]
    nodes = [dict(node, input_start=mapping[node["input_start"]])
             if index in reachable and node["kind"] == "input" and node["input_start"] in mapping else node
             for index, node in enumerate(nodes)]
    return dict(graph, nodes=nodes), compact


def retain_pair_couplings(graph, pairs, input_components):
    """Keep raw pairs on the existing left-deep contraction spine."""
    if not pairs or any(max(pair.left, pair.right) >= input_components for pair in pairs):
        return None
    nodes = list(graph["nodes"])
    blocks = list(graph["local_cg"])
    reachable = reachable_cg_spines(nodes, graph["roots"])
    operands = reachable | {nodes[i]["right_id"] for i in reachable if nodes[i]["kind"] != "input"}
    packed = {nodes[i]["input_start"]: i for i in operands
              if nodes[i]["kind"] == "input" and nodes[i]["input_start"] >= input_components}
    raw = {node["input_start"]: i for i, node in enumerate(nodes)
           if node["kind"] == "input" and node["input_start"] < input_components}
    retained = set(packed.values())
    for pair in pairs:
        index = packed[input_components + pair.offset]
        nodes[index] = dict(kind="coupling", left_id=raw[pair.left], right_id=raw[pair.right],
                            irrep_dim=nodes[index]["irrep_dim"], cg_id=len(blocks))
        blocks.append(pair.block)

    transposed = {}
    for index in sorted(reachable):
        node = nodes[index]
        if node["kind"] == "input" or node["right_id"] not in retained:
            continue
        left, right, cg = (node[field] for field in ("left_id", "right_id", "cg_id"))
        if nodes[left]["kind"] != "input":
            return None
        if cg not in transposed:
            block = blocks[cg]
            out, lhs, rhs = block["shape"]
            transposed[cg] = len(blocks)
            blocks.append(dict(block, shape=(out, rhs, lhs), left_components=block["right_components"],
                               right_components=block["left_components"]))
        nodes[index] = dict(node, left_id=right, right_id=left, cg_id=transposed[cg])
    return dict(graph, nodes=nodes, local_cg=blocks)


def cache_first_couplings(graph, pairs, input_components, channels, *, add_missing=False, remap_roots=True):
    import numpy as np

    component_channels = (channels,) * input_components if isinstance(channels, int) else channels
    original = graph["nodes"]
    nodes = list(original)
    blocks = graph["local_cg"]
    pairs = list(pairs)
    next_offset = max((p.offset + p.block["shape"][0] for p in pairs), default=0)
    data = {}
    for k, pair in enumerate(pairs):
        value = dense_block(pair.block)
        if pair.left == pair.right:
            value = 0.5 * (value + value.swapaxes(1, 2))
        data.setdefault((pair.left, pair.right, value.shape), []).append((k, value))
    reachable = reachable_cg_spines(original, graph["roots"])
    synthetic = {original[i]["input_start"]: i for i in sorted(reachable)
                 if original[i]["kind"] == "input" and original[i]["input_start"] >= input_components}
    for i in sorted(reachable):
        node = original[i]
        if node["kind"] == "input":
            continue
        k = node["right_id"]
        rhs = original[k]
        if rhs["kind"] == "input" and rhs["input_start"] >= input_components:
            synthetic[rhs["input_start"]] = k
    # Preserve the exact primitive pair polynomial, including repeated-input symmetry.
    remap = {}
    for i in sorted(reachable):
        node = original[i]
        if node["kind"] == "input":
            continue
        a, b = (original[node[field]] for field in ("left_id", "right_id"))
        if a["kind"] != "input" or b["kind"] != "input":
            continue
        left, right = a["input_start"], b["input_start"]
        if left >= input_components or right >= input_components:
            continue
        width = min(component_channels[left], component_channels[right])
        block = blocks[node["cg_id"]]
        value = dense_block(block)
        if left == right:
            value = 0.5 * (value + value.swapaxes(1, 2))
        canonical = value if left <= right else value.swapaxes(1, 2)
        matches = data.get((min(left, right), max(left, right), canonical.shape), ())
        chosen = next((k for k, candidate in matches if
                       np.linalg.norm(canonical - candidate) <= 1e-7 * np.linalg.norm(canonical)), None)
        if chosen is None:
            if not add_missing:
                continue
            pairs.append(RightPair(next_offset, left, right, block, width))
            place = input_components + next_offset
            next_offset += node["irrep_dim"]
            nodes[i] = dict(kind="input", input_start=place, irrep_dim=node["irrep_dim"])
            remap[i] = i
        else:
            pair = pairs[chosen]
            pairs[chosen] = pair._replace(limit=max(pair.limit, width))
            place = input_components + pair.offset
            remap[i] = synthetic[place]
    for i, node in enumerate(nodes):
        if node["kind"] != "input":
            nodes[i] = dict(node, left_id=remap.get(node["left_id"], node["left_id"]),
                           right_id=remap.get(node["right_id"], node["right_id"]))
    roots = graph["roots"]
    if remap_roots:
        roots = [dict(root, node_id=remap.get(root["node_id"], root["node_id"])) for root in roots]
    pairs = [pair._replace(limit=min(pair.limit, component_channels[pair.left], component_channels[pair.right]))
             for pair in pairs]
    return dict(graph, nodes=nodes, roots=roots), pairs


def orient_pair_families(graph, projection, limits, input_components, *, explore=False):
    """Choose which packed pair is the parent so more terminal CGs share a seed."""
    nodes = list(graph["nodes"])
    blocks = list(graph["local_cg"])
    roots = graph["roots"]
    root_uses = defaultdict(list)
    live = reachable_cg_spines(nodes, roots)
    for root in roots:
        root_uses[root["node_id"]].append(root)
    parents = {nodes[i]["left_id"] for i in live if nodes[i]["kind"] != "input"}
    by_shape = defaultdict(list)
    for i, block in enumerate(blocks):
        by_shape[tuple(block["shape"])].append(i)

    def rows(block, transpose=False):
        a, b = block["left_components"], block["right_components"]
        if transpose:
            a, b = b, a
        edges = list(zip(a, b, block["coefficients"], strict=True))
        ends = block["output_offsets"]
        return [sorted(edges[first:end]) for first, end in zip(ends[:-1], ends[1:], strict=True)]

    @lru_cache(None)
    def transposed_coupling(index):
        block = blocks[index]
        size, a, b = block["shape"]
        shape = (size, b, a)
        transposed = rows(block, True)
        flat = [edge for row in transposed for edge in row]
        for j in by_shape[shape]:
            other = rows(blocks[j])
            if list(map(len, transposed)) != list(map(len, other)):
                continue
            edges = [edge for row in other for edge in row]
            if [(x, y) for x, y, _ in flat] != [(x, y) for x, y, _ in edges]:
                continue
            if all(abs(v - w) <= 1e-7 for (_, _, v), (_, _, w) in zip(flat, edges, strict=True)):
                return j, 1
            if all(abs(v + w) <= 1e-7 for (_, _, v), (_, _, w) in zip(flat, edges, strict=True)):
                return j, -1
        ends = [0]
        for row in transposed:
            ends.append(ends[-1] + len(row))
        new = len(blocks)
        blocks.append(dict(shape=shape, output_offsets=ends, left_components=[e[0] for e in flat],
                           right_components=[e[1] for e in flat], coefficients=[e[2] for e in flat]))
        by_shape[shape].append(new)
        return new, 1

    def packed(index):
        operand = nodes[index]
        return operand["kind"] == "input" and operand["input_start"] >= input_components

    choices, families = {}, defaultdict(set)
    anchors = Counter()
    for position, root in enumerate(roots):
        i, basis, out = (root[key] for key in ("node_id", "selected_basis_id", "output_component_offset"))
        node = nodes[i]
        if node["kind"] == "input" or i in parents or len(root_uses[i]) != 1:
            continue
        a, b, cg = (node[key] for key in ("left_id", "right_id", "cg_id"))
        c = limits[basis]
        fixed = (a, cg, out, c)
        if a == b or not packed(a) or not packed(b):
            anchors[fixed] += 1
            continue
        reverse, phase = transposed_coupling(cg)
        rotated = (b, reverse, out, c)
        choices[position] = fixed, rotated, phase
        families[fixed].add(position)
        families[rotated].add(position)

    @lru_cache(None)
    def savings(key, length):
        block = blocks[key[1]]
        edges = len(block["coefficients"])
        width = max(block["right_components"], default=-1) + 1
        return key[3] * max(0, (length - 1) * edges - length * width)

    def seed(order, profitable):
        selected = {}
        for key in order:
            remaining = families[key] - selected.keys()
            if profitable(key, len(remaining)):
                selected.update((position, key) for position in remaining)
        for position, (fixed, _, _) in choices.items():
            selected.setdefault(position, fixed)
        return selected

    score_order = sorted(families, key=lambda key: (-savings(key, len(families[key]) + anchors[key]), key))
    size_order = sorted(families, key=lambda key: (-len(families[key]), key))

    def optimize(selected):
        counts = anchors + Counter(selected.values())
        for _ in range(3):
            changed = False
            for key in score_order:
                pending = sorted(position for position in families[key] if selected[position] != key)
                if not pending:
                    continue
                lost = Counter(selected[position] for position in pending)
                gain = savings(key, counts[key] + len(pending)) - savings(key, counts[key])
                gain += sum(savings(previous, counts[previous] - size) - savings(previous, counts[previous])
                            for previous, size in lost.items())
                if gain <= 0:
                    continue
                changed = True
                counts.subtract(lost)
                counts[key] += len(pending)
                selected.update((position, key) for position in pending)
            if not changed:
                break
        return sum(savings(key, count) for key, count in counts.items()), selected

    starts = [seed(size_order, lambda _, count: count > 1)]
    if explore:
        starts.extend((
            seed(score_order, lambda key, count: savings(key, count + anchors[key]) > savings(key, anchors[key])),
            {position: fixed for position, (fixed, _, _) in choices.items()},
        ))
    _, selected = max(map(optimize, starts), key=lambda trial: trial[0])

    output = list(roots)
    weights = list(projection)
    for position, key in sorted(selected.items()):
        fixed, rotated, phase = choices[position]
        if key == fixed:
            continue
        root = roots[position]
        node = nodes[root["node_id"]]
        output[position] = dict(root, node_id=len(nodes))
        nodes.append(dict(node, left_id=node["right_id"], right_id=node["left_id"], cg_id=rotated[1]))
        if phase == -1:
            basis = root["selected_basis_id"]
            weights[basis] = tuple((i, -c) for i, c in weights[basis])
    return dict(graph, nodes=nodes, roots=output, local_cg=blocks), weights


def select_reassociated_pair_basis(plan, original, factors, limits, input_components, **options):
    return select_reassociated_pair_bases(plan, original, factors, limits, input_components, **options)[0]


def select_reassociated_pair_bases(plan, original, factors, limits, input_components, *,
                                    maximum_degree=None, reconstruction_tolerance=3e-7,
                                    private_spines=False, raw_tile=0):
    """Select exact pair bases from the same output polynomial family."""

    plan, alternatives = balanced_associations(
        plan, original, factors, limits, input_components, budget=4, diverse=False,
        paired_chains=True, minimum_degree=3, maximum_degree=maximum_degree, private_spines=private_spines,
    )
    choices = select_bases(plan, original, factors, limits, input_components, cost_powers=(1.5,), cost_cap=64,
                           alternatives=alternatives, account_alternative_uses=True,
                           reconstruction_tolerance=reconstruction_tolerance, raw_tile=raw_tile)
    selected = []
    for choice in choices:
        graph, pairs = compact_right_pairs(choice.graph, choice.pairs, input_components)
        selected.append(choice._replace(graph=graph, pairs=pairs))
    return tuple(selected)


def select_private_bases(graph, factors, limits, input_components, coefficient_dtype, channel_tile):
    """Use the existing joint basis where its pairs can stay on a private spine."""
    families = []
    for root in graph["roots"]:
        scalar, _ = factors[root["selected_basis_id"]]
        if 3 <= root["degree"] - len(scalar) <= 4:
            families.append((root["composition"], root["output_component_offset"], tuple(sorted(scalar))))
    if len(set(families)) == len(families):
        return (None,)
    sources = tuple(root["selected_basis_id"] for root in graph["roots"])
    weights = tuple(((source, 1.),) for source in sources)
    source_factors = {slot: factors[source] for slot, source in enumerate(sources)}
    seed = Recoupled(graph, source_factors, limits, weights, [], (0, 0))
    tolerance = max(2e-13, 3 * np.finfo(coefficient_dtype).eps)
    choices = select_reassociated_pair_bases(
        seed, graph, factors, limits, input_components,
        maximum_degree=4, reconstruction_tolerance=tolerance, private_spines=True, raw_tile=channel_tile)
    result = []
    for selected in choices:
        retained = retain_pair_couplings(selected.graph, selected.pairs, input_components) if any(
            len(row) > 1 for row in selected.weights) else None
        if retained is None:
            result.append(None)
            continue
        retained["nodes"] = [dict(node, degree=2) if node["kind"] == "coupling" and "degree" not in node else node
                             for node in retained["nodes"]]
        result.append(selected._replace(graph=retained))
    return tuple(result)


def balanced_associations(plan, original, scalar_factors, limits, input_components, *, budget=8,
                          diverse=True, paired_prefix=False, paired_chains=False, minimum_degree=4,
                          maximum_degree=None, private_spines=False):
    """Enumerate candidate pair-plus-prefix trees for each output polynomial space."""
    nodes, blocks = list(plan.graph["nodes"]), list(plan.graph["local_cg"])
    pairs = list(plan.pairs)
    offset = max((p.offset + p.block["shape"][0] for p in pairs), default=0)
    synthetic = {node["input_start"]: i for i, node in enumerate(nodes)
                 if node["kind"] == "input" and node["input_start"] >= input_components}
    pair_nodes = {(pair.left, pair.right, pair.block["shape"][0] // 2):
                  (synthetic[input_components + pair.offset], i) for i, pair in enumerate(pairs)}
    couplings = {(node["left_id"], node["right_id"], node["cg_id"]): i
                 for i, node in enumerate(nodes) if node["kind"] != "input"}
    by_shape = defaultdict(list)
    for i, block in enumerate(blocks):
        by_shape[block["shape"]].append(i)

    def angular(index):
        return nodes[index]["irrep_dim"] // 2

    @lru_cache(None)
    def coupling(out, left, right):
        candidate = coupling_block(out, left, right)
        dense = dense_block(candidate)
        for i in by_shape[candidate["shape"]]:
            if np.linalg.norm(dense_block(blocks[i]) - dense) <= 1e-7 * np.linalg.norm(dense):
                return i
        index = len(blocks)
        blocks.append(candidate)
        by_shape[candidate["shape"]].append(index)
        return index

    def new_node(left, right, out, degree):
        cg = coupling(out, angular(left), angular(right))
        key = left, right, cg
        index = couplings.get(key)
        if index is None:
            index = couplings[key] = len(nodes)
            nodes.append(dict(kind="coupling", left_id=left, right_id=right, irrep_dim=2 * out + 1,
                              cg_id=cg, degree=degree))
        return index

    def right_pair(left, right, out, limit):
        nonlocal offset
        a, b = nodes[left]["input_start"], nodes[right]["input_start"]
        key = a, b, out
        old = pair_nodes.get(key)
        if old is not None:
            index, slot = old
            pair = pairs[slot]
            if limit > pair.limit:
                pairs[slot] = pair._replace(limit=limit)
            return index
        block = blocks[coupling(out, angular(left), angular(right))]
        index = len(nodes)
        pair_nodes[key] = index, len(pairs)
        pairs.append(RightPair(offset, a, b, block, limit))
        nodes.append(dict(kind="input", input_start=input_components + offset, irrep_dim=2 * out + 1))
        offset += 2 * out + 1
        return index

    @lru_cache(None)
    def inputs(index):
        node = nodes[index]
        if node["kind"] == "input":
            return (index,)
        return (*inputs(node["left_id"]), *inputs(node["right_id"]))

    def edges(out, a, b):
        return len(blocks[coupling(out, a, b)]["coefficients"])

    def splits(raw, out):
        taken = set()
        for left, right in combinations(range(len(raw)), 2):
            pair = raw[left], raw[right]
            prefix = tuple(i for k, i in enumerate(raw) if k not in (left, right))
            arrangement = prefix, pair
            if arrangement in taken:
                continue
            taken.add(arrangement)
            a, b = map(angular, pair)
            for q in range(abs(a - b), a + b + 1):
                if pair[0] == pair[1] and q % 2:
                    continue
                for p in range(abs(q - out), q + out + 1):
                    pair_work = edges(q, a, b) + edges(out, p, q)
                    for left_tree, left_work in left_splits(prefix, p):
                        yield pair_work + left_work, left_tree, pair, p, q

    def left_splits(prefix, p):
        if len(prefix) == 1:
            first, = prefix
            if p == angular(first):
                yield (first, -1, -1, p), 0
            return
        if len(prefix) == 2:
            first, second = prefix
            a, b = angular(first), angular(second)
            if abs(a - b) <= p <= a + b and (first != second or p % 2 == 0):
                yield (first, second, -1, p), edges(p, a, b)
            return
        for last in sorted(set(prefix)):
            before = list(prefix)
            before.remove(last)
            first, second = before
            a, b, c = angular(first), angular(second), angular(last)
            for middle in range(max(abs(a - b), abs(c - p)), min(a + b, c + p) + 1):
                if first != second or middle % 2 == 0:
                    yield (first, second, last, middle), edges(middle, a, b) + edges(p, middle, c)

    def quartic_spines(raw, out):
        for last in sorted(set(raw)):
            prefix = list(raw)
            prefix.remove(last)
            angular_last = angular(last)
            for p in range(abs(angular_last - out), angular_last + out + 1):
                terminal = edges(out, p, angular_last)
                for left, work in left_splits(prefix, p):
                    yield work + terminal, left, last, p

    def paired_prefixes(raw, out):
        partitions = set()
        for last in sorted(set(raw)):
            prefix = list(raw)
            prefix.remove(last)
            l = angular(last)
            for i, j in combinations(range(len(prefix)), 2):
                a = (prefix[i], prefix[j])
                b = tuple(value for k, value in enumerate(prefix) if k not in (i, j))
                left, right = sorted((a, b))
                key = left, right, last
                if key in partitions:
                    continue
                partitions.add(key)
                al, ar = map(angular, left)
                bl, br = map(angular, right)
                for p in range(abs(l - out), l + out + 1):
                    terminal = edges(out, p, l)
                    for q in range(abs(al - ar), al + ar + 1):
                        if left[0] == left[1] and q % 2:
                            continue
                        first = edges(q, al, ar)
                        for r in range(max(abs(bl - br), abs(p - q)), min(bl + br, p + q) + 1):
                            if right[0] == right[1] and r % 2:
                                continue
                            if left == right and q == r and p % 2:
                                continue
                            cost = terminal + first + edges(r, bl, br) + edges(p, q, r)
                            yield cost, left, right, last, p, q, r

    def pair_support(pair):
        left, right = map(angular, pair)
        for rank in range(abs(left - right), left + right + 1):
            if pair[0] != pair[1] or rank % 2 == 0:
                yield rank, edges(rank, left, right)

    def paired_plans(raw, out, beam):
        if len(raw) == 4:
            for a, b in combinations(range(len(raw)), 2):
                left = raw[a], raw[b]
                right = tuple(value for i, value in enumerate(raw) if i not in (a, b))
                if left > right:
                    continue
                for x, x_work in pair_support(left):
                    for y, y_work in pair_support(right):
                        if out < abs(x - y) or out > x + y:
                            continue
                        if left == right and (x > y or (x == y and out % 2)):
                            continue
                        work = x_work + y_work + edges(out, x, y)
                        yield work, (left, right), (out,), (x, y)
            return
        if len(raw) % 2:
            selections = ((i,) for i in range(len(raw)))
        else:
            selections = combinations(range(len(raw)), 2)
        for slots in selections:
            tail = tuple(raw[i] for i in slots)
            prefix = tuple(value for i, value in enumerate(raw) if i not in slots)
            support = pair_support(tail) if len(tail) == 2 else ((angular(tail[0]), 0),)
            for z, z_work in support:
                for p in range(abs(z - out), z + out + 1):
                    terminal = z_work + edges(out, p, z)
                    previous = paired_plans(prefix, p, beam) if len(prefix) == 4 else prefix_options(prefix, p, beam)
                    for work, operands, stages, ranks in previous:
                        yield work + terminal, (*operands, tail), (*stages, out), (*ranks, z)

    @lru_cache(None)
    def prefix_options(raw, out, beam):
        return tuple(nsmallest(beam, set(paired_plans(raw, out, beam))))

    spaces = defaultdict(list)
    for root in original["roots"]:
        basis = root["selected_basis_id"]
        raw = tuple(sorted(inputs(root["node_id"])))
        if maximum_degree is not None and len(raw) > maximum_degree:
            continue
        if not minimum_degree <= len(raw) <= 5 and not (paired_chains and len(raw) >= 6):
            continue
        key = root["composition"], root["output_component_offset"], tuple(sorted(scalar_factors[basis][0]))
        spaces[key].append((basis, raw, angular(root["node_id"])))

    alternatives = {}
    for key, choices in spaces.items():
        _, raw, out = choices[0]
        if any(other != raw or kind != out for _, other, kind in choices):
            continue
        limit = max(limits[basis] for basis, _, _ in choices)
        count = budget * len(choices) + 2 * budget
        if private_spines and len(raw) == 4:
            selected = []
            for _, (a, b, c, middle), d, p in nsmallest(count, set(quartic_spines(raw, out))):
                first = new_node(a, b, middle, 2)
                prefix = new_node(first, c, p, 3)
                selected.append(new_node(prefix, d, out, 4))
            alternatives[key] = tuple(dict.fromkeys(selected))
            continue
        ordered = sorted(set(splits(raw, out))) if len(raw) < 6 else []
        if diverse:
            branches = {}
            for tree in ordered:
                _, _, pair, _, q = tree
                branches.setdefault((pair, q), tree)
            representatives = tuple(branches.values())[:count // 2]
            prioritized = set(representatives)
            ordered = [*representatives, *(tree for tree in ordered if tree not in prioritized)]
        selected = []
        for _, (first, second, last, middle), (a, b), p, q in ordered[:count]:
            first_node = first if second < 0 else new_node(first, second, middle, 2)
            left = first_node if last < 0 else new_node(first_node, last, p, 3)
            right = right_pair(a, b, q, limit)
            selected.append(new_node(left, right, out, len(raw)))
        if len(raw) >= 6:
            orders = sorted(set(paired_plans(raw, out, count)))
            if diverse:
                layouts = {}
                for order in orders:
                    layouts.setdefault(order[1], order)
                representatives = tuple(layouts.values())[:count // 2]
                first = set(representatives)
                orders = [*representatives, *(order for order in orders if order not in first)]
            for _, operands, stages, ranks in orders[:count]:
                first, second = operands[0]
                left = right_pair(first, second, ranks[0], limit)
                degree = 2
                for raw_input, rank, output_rank in zip(operands[1:], ranks[1:], stages, strict=True):
                    if len(raw_input) == 1:
                        right = raw_input[0]
                    else:
                        right = right_pair(*raw_input, rank, limit)
                    degree += len(raw_input)
                    left = new_node(left, right, output_rank, degree)
                selected.append(left)
        if paired_prefix and len(raw) == 5:
            for _, (a, b), (c, d), last, p, q, r in sorted(paired_prefixes(raw, out))[:count // 2]:
                first = new_node(a, b, q, 2)
                second = right_pair(c, d, r, limit)
                prefix = new_node(first, second, p, 4)
                selected.append(new_node(prefix, last, out, 5))
        alternatives[key] = tuple(dict.fromkeys(selected))
    return plan._replace(graph=dict(plan.graph, nodes=nodes, local_cg=blocks), pairs=pairs), alternatives


def factor_scalar_inputs(dag):
    """Pull proportional one-column couplings into each root weight."""
    original = dag["nodes"]
    blocks = dag["local_cg"]
    nodes, normalized = [], []
    shared = {}

    def scaled_identity(block, width, scalar_right):
        lhs, rhs, coefficients = (block[name] for name in
                                  ("left_components", "right_components", "coefficients"))
        if len(lhs) != width or list(block["output_offsets"]) != list(range(width + 1)):
            return None
        if len(set(coefficients)) != 1:
            return None
        scalar, vector = (rhs, lhs) if scalar_right else (lhs, rhs)
        if any(scalar) or list(vector) != list(range(width)):
            return None
        return coefficients[0]

    for node in original:
        width = node["irrep_dim"]
        if node["kind"] == "input":
            normalized.append((len(nodes), (), 1.))
            nodes.append(node)
            continue
        left, factors, scale = normalized[node["left_id"]]
        right, right_factors, _ = normalized[node["right_id"]]
        assert not right_factors
        lhs, rhs = nodes[left], nodes[right]
        cg = node["cg_id"]
        coefficients = blocks[cg]
        if rhs["kind"] == "input" and rhs["irrep_dim"] == 1 and lhs["irrep_dim"] == width:
            scalar = scaled_identity(coefficients, width, True)
            if scalar is not None:
                normalized.append((left, (*factors, rhs["input_start"]), scale * scalar))
                continue
        if lhs["kind"] == "input" and lhs["irrep_dim"] == 1 and rhs["irrep_dim"] == width:
            scalar = scaled_identity(coefficients, width, False)
            if scalar is not None:
                normalized.append((right, (*factors, lhs["input_start"]), scale * scalar))
                continue
        key = (left, right, cg)
        index = shared.get(key)
        if index is None:
            index = shared[key] = len(nodes)
            nodes.append(dict(node, left_id=left, right_id=right))
        normalized.append((index, factors, scale))
    roots, root_factors = [], {}
    for root in dag["roots"]:
        index, factors, scale = normalized[root["node_id"]]
        roots.append(dict(root, node_id=index))
        root_factors[root["selected_basis_id"]] = (factors, scale)
    return dict(dag, nodes=nodes, roots=roots), root_factors



def scalar_terms(roots, factors, *, tangents=False):
    """Emit scalar factors and their adjoints, optionally with a direction."""
    declarations, products, directions, lookup = [], {}, {}, {}

    def without(raw, component):
        values = list(raw)
        values.remove(component)
        return tuple(values)

    def multiply(raw):
        if not raw:
            return "Element(1)"
        if raw not in products:
            name = products[raw] = f"scalar_factor_{len(products)}"
            expr = " * ".join(f"feature[{i}]" for i in raw)
            declarations.append(f"    const Element {name} = {expr};")
        return products[raw]

    def mixed(raw):
        if not raw:
            return "Element(0)"
        if raw not in directions:
            name = directions[raw] = f"scalar_direction_{len(directions)}"
            terms = []
            for i, count in Counter(raw).items():
                coefficient = "" if count == 1 else f"Element({count}) * "
                value = multiply(without(raw, i))
                terms.append(f"{coefficient}{value} * direction[{i}]")
            declarations.append(f"    const Element {name} = {' + '.join(terms)};")
        return directions[raw]

    def scale(value, coefficient):
        return value if coefficient == 1 else f"(Element({coefficient:.17g}) * {value})"

    for _, offset, *_ in roots:
        raw, coefficient = factors[offset]
        if not raw and coefficient == 1:
            continue
        raw = tuple(sorted(raw))
        product = scale(multiply(raw), coefficient)
        direction = scale(mixed(raw), coefficient) if tangents else None
        adjoints = []
        for component, count in Counter(raw).items():
            other = without(raw, component)
            weight = count * coefficient
            term = (component, scale(multiply(other), weight))
            adjoints.append((*term, scale(mixed(other), weight)) if tangents else term)
        lookup[offset] = (product, direction, adjoints) if tangents else (product, adjoints)
    return declarations, lookup
