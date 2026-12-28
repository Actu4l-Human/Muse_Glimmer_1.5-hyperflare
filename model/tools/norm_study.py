"""Same-input centered RMSNorm reduction probes for the native Glimmer reference."""


def _pairwise_mean(squares):
    """Fix the FP32 addition tree on the hidden axis, independent of leading axes."""
    import torch

    width = remaining = squares.shape[-1]
    while remaining > 1:
        paired = remaining - remaining % 2
        sums = squares[..., :paired:2] + squares[..., 1:paired:2]
        if paired != remaining:
            sums = torch.cat((sums, squares[..., -1:]), dim=-1)
        squares = sums
        remaining = (remaining + 1) // 2
    return squares * (1.0 / width)


def _apply_centered_norm(x, mean, scale, eps):
    adjusted = mean + eps
    inverse = adjusted.rsqrt()
    unscaled = x * inverse
    return adjusted, inverse, unscaled, unscaled * scale


def stable_centered_rms_norm(values, weight, eps):
    """Use an eager FP32 addition tree on the last axis without padding other axes."""
    x = values.float()
    mean = _pairwise_mean(x.pow(2))
    _, _, _, scaled = _apply_centered_norm(x, mean, 1.0 + weight.float(), eps)
    return scaled.type_as(values)


def _stages(x, mean, scale, eps, dtype):
    adjusted, inverse, unscaled, scaled = _apply_centered_norm(x, mean, scale, eps)
    return {
        'mean_of_squares': mean,
        'mean_plus_epsilon': adjusted,
        'inverse_rms': inverse,
        'unscaled_fp32': unscaled,
        'scaled_fp32': scaled,
        'output': scaled.to(dtype),
    }


def _measure(pairs):
    """Reduce scalar and hidden-axis comparisons in batches without a device sync."""
    import torch

    by_size = {}
    for name, candidate, expected in pairs:
        by_size.setdefault(expected.numel(), []).append((name, candidate, expected))
    names, results = [], []
    for group in by_size.values():
        names.extend(name for name, _, _ in group)
        a = torch.stack([candidate.flatten() for _, candidate, _ in group]).double()
        b = torch.stack([expected.flatten() for _, _, expected in group]).double()
        delta = a - b
        results.append(torch.stack((delta.isfinite().all(dim=-1), delta.count_nonzero(dim=-1),
                                    delta.abs().amax(dim=-1)), dim=-1))
    return names, torch.cat(results) if len(results) > 1 else results[0]


class CenteredNormStudy:
    """Observe one real token per native norm site and retain only compact statistics."""

    def __init__(self, padded_rows=128):
        if padded_rows < 2:
            raise ValueError('expected at least two rows for the padded control')
        self.padded_rows = padded_rows
        self._sites = {}

    def observe(self, layer, component, values, weight, eps, *, native_output=None):
        """Compare methods on the same unpadded input; optional native output checks the replay."""
        import torch

        if values.ndim not in (2, 3) or not values.numel() or values.numel() != values.shape[-1]:
            raise ValueError('norm study expects exactly one nonempty rank-2 or rank-3 hidden row')
        site = layer, component
        if site in self._sites:
            raise ValueError(f'duplicate centered norm study site: {site}')

        with torch.no_grad():
            width = values.shape[-1]
            x = values.float()
            xp = x.new_zeros((self.padded_rows, width))
            xp[0].copy_(x.reshape(width))
            squares, padded_squares = x.pow(2), xp.pow(2)
            w = weight.float()
            scale = 1.0 + w
            x64 = x.double()
            squares64 = x64.square()
            mean64 = squares64.mean(dim=-1, keepdim=True)
            rounded_squares_mean64 = squares.double().mean(dim=-1, keepdim=True)
            scale64 = 1.0 + w.double()
            ideal = (x64 * (mean64 + eps).sqrt().reciprocal()) * scale64
            rounded_ideal = ideal.to(values.dtype)

            one = _stages(x, squares.mean(dim=-1, keepdim=True), scale, eps, values.dtype)
            padded_native = _stages(xp, padded_squares.mean(dim=-1, keepdim=True), scale, eps, values.dtype)
            padded_native = {key: value[0] for key, value in padded_native.items()}
            one_output = one['output'] if native_output is None else native_output
            replay = _stages(x, padded_native['mean_of_squares'].reshape_as(one['mean_of_squares']),
                             scale, eps, values.dtype)['output']

            actual_inverse = one['inverse_rms'].double()
            pairs = [
                (('fp32_rounding', 'squares'), squares, squares64),
                (('fp32_rounding', 'square_then_fp64_mean'), rounded_squares_mean64, mean64),
                (('fp32_rounding', 'centered_scale'), scale, scale64),
                (('fp32_rounding', 'epsilon_add'), one['mean_plus_epsilon'], one['mean_of_squares'].double() + eps),
                (('fp32_rounding', 'inverse_rms'), one['inverse_rms'],
                 one['mean_plus_epsilon'].double().sqrt().reciprocal()),
                (('fp32_rounding', 'normalization_product'), one['unscaled_fp32'], x64 * actual_inverse),
                (('fp32_rounding', 'scale_product'), one['scaled_fp32'], one['unscaled_fp32'].double() * scale.double()),
                (('fp32_rounding', 'output_cast'), one['output'], one['scaled_fp32']),
                (('padded_vs_one_row', 'native', 'squares'), padded_squares[0], squares),
                (('padded_vs_one_row', 'native', 'output_after_substituting_only_padded_mean'), padded_native['output'],
                 replay),
            ]
            if native_output is not None:
                pairs.append((('actual_vs_replayed_one_row', 'output'), native_output, one['output']))
            for key in one:
                pairs.append((('padded_vs_one_row', 'native', key), padded_native[key],
                              one_output if key == 'output' else one[key]))

            def against_fp64(method, stages, output):
                for key, candidate, expected in (
                    ('reduction_and_reciprocal', stages['mean_of_squares'], rounded_squares_mean64),
                    ('mean_of_squares', stages['mean_of_squares'], mean64),
                    ('scaled_fp32', stages['scaled_fp32'], ideal),
                    ('output', output, ideal),
                    ('output_vs_rounded_fp64', output, rounded_ideal),
                ):
                    pairs.append((('against_fp64', method, key), candidate, expected))

            against_fp64('native_one_row', one, one_output)
            against_fp64('native_padded', padded_native, padded_native['output'])

            def sum_mean(terms):
                return terms.sum(dim=-1, keepdim=True) * (1.0 / width)

            for method, mean_fn in (('fp32_sum_times_reciprocal', sum_mean), ('fp32_pairwise', _pairwise_mean)):
                single = _stages(x, mean_fn(squares), scale, eps, values.dtype)
                many_mean = mean_fn(padded_squares)
                if method == 'fp32_pairwise':
                    many = {key: value[0] for key, value in _stages(xp, many_mean, scale, eps, values.dtype).items()}
                else:
                    # This variant only replays the padded reduction; reuse the real row for later stages.
                    many = _stages(x, many_mean[0].reshape_as(single['mean_of_squares']), scale, eps, values.dtype)
                against_fp64(method, single, single['output'])
                against_fp64(f'{method}_padded', many, many['output'])
                for key in ('mean_of_squares', 'output'):
                    native_one = one_output if key == 'output' else one[key]
                    pairs.extend((
                        (('padded_vs_one_row', method, key), many[key], single[key]),
                        (('candidate_vs_native', method, 'one_row', key), single[key], native_one),
                        (('candidate_vs_native', method, 'padded', key), many[key], padded_native[key]),
                    ))
            self._sites[site] = _measure(pairs)

    def report(self):
        """Return scalar-only per-layer error and per-component aggregates."""
        import torch

        by_device = {}
        for (layer, name), (paths, metrics) in self._sites.items():
            by_device.setdefault(metrics.device, []).append((layer, name, paths, metrics))
        components = {}
        for batch in by_device.values():
            numbers = iter(torch.cat([metrics for _, _, _, metrics in batch]).tolist())
            for layer, name, paths, _ in batch:
                component = components.setdefault(name, {'layers': [], 'aggregate': {}})
                row = {'layer_index_0_based': layer}
                for path in paths:
                    finite, different, max_error = next(numbers)
                    _store_metric(row, path, {
                        'finite': bool(finite),
                        'different_values': int(different) if finite else None,
                        'max_absolute_error': max_error if finite else None,
                    })
                    _add_aggregate(component['aggregate'], path, finite, different, max_error)
                component['layers'].append(row)
        return {
            'description': ('Every comparison starts with one identical native input row; padded controls append '
                            'zeros and observe only row zero. FP64 starts with the pinned FP32 input/weight casts '
                            'and evaluates the full formula. FP32 rounding probes isolate each operation with '
                            'its already-rounded operands.'),
            'shape_control': ('CUDA native reduction uses the number of output rows to choose block dimensions '
                              'and partition the hidden-axis additions, so its FP32 summation order can change. '
                              'The mean-substitution check replays only the padded native mean '
                              'with one-row pointwise arithmetic. The pairwise method fixes the FP32 tree; '
                              'the sum-times-reciprocal variant pads only the reduction.'),
            'native_output_sites_observed': sum(('actual_vs_replayed_one_row', 'output') in paths
                                                for paths, _ in self._sites.values()),
            'padded_rows': self.padded_rows,
            'layers_observed': len({layer for layer, _ in self._sites}),
            'sites_observed': len(self._sites),
            'components': components,
        }


def _metric_parent(tree, path):
    for key in path[:-1]:
        tree = tree.setdefault(key, {})
    return tree


def _store_metric(tree, path, value):
    _metric_parent(tree, path)[path[-1]] = value


def _add_aggregate(tree, path, finite, different, max_error):
    summary = _metric_parent(tree, path).setdefault(path[-1], {
        'nonfinite_sites': 0, 'sites_with_differences': 0, 'different_values': 0, 'max_absolute_error': None,
    })
    if finite:
        summary['sites_with_differences'] += int(different != 0)
        summary['different_values'] += int(different)
        previous = summary['max_absolute_error']
        summary['max_absolute_error'] = max_error if previous is None else max(previous, max_error)
    else:
        summary['nonfinite_sites'] += 1
