"""CPU edge tests for the native diagnostic's checkpoint and activation layouts."""
from importlib.util import find_spec
from types import SimpleNamespace
import unittest

from hardware_reference import _activation_row, _join_weights, _launch_comparison


@unittest.skipUnless(find_spec('torch'), 'requires CPU PyTorch')
class PackedCheckpointTests(unittest.TestCase):
    @staticmethod
    def part(code, scale, gain=0.5):
        import torch

        return SimpleNamespace(packed=torch.full((1, 24), code, dtype=torch.uint8),
                               scales=torch.full((1, 3), scale, dtype=torch.uint8).view(torch.float8_e4m3fn),
                               weight_scale_2=torch.tensor(gain), input_scale=torch.tensor(0.125))

    def test_group_keeps_checkpoint_order_bytes_and_zeros_both_padding_axes(self):
        import torch

        first, second = self.part(0xF2, 0x38), self.part(0x13, 0x40)
        second.weight_scale_2 = second.weight_scale_2.reshape(1)
        packed, scales, logical_k = _join_weights((first, second), activation_scaled=True, row_alignment=4)

        self.assertEqual(logical_k, 48)
        self.assertEqual(packed.tolist(), [[0xF2] * 24 + [0] * 40, [0x13] * 24 + [0] * 40, [0] * 64, [0] * 64])
        self.assertEqual(scales.view(torch.uint8).tolist(),
                         [[0x38] * 3 + [0] * 5, [0x40] * 3 + [0] * 5, [0] * 8, [0] * 8])

    def test_fused_projection_cannot_silently_use_first_parts_calibration(self):
        first, second = self.part(0xF2, 0x38), self.part(0x13, 0x40, gain=1.0)
        with self.assertRaisesRegex(ValueError, 'checkpoint calibration'):
            _join_weights((first, second), activation_scaled=True, row_alignment=1)


@unittest.skipUnless(find_spec('torch') and find_spec('hyperflare_recipes'), 'requires CPU exporter recipes')
class PackedActivationTests(unittest.TestCase):
    def test_decode_row_zero_ignores_other_rows_and_k_padding_across_scale_tiles(self):
        import torch

        workspace = torch.full((128 + 2 * 512,), 0x7F, dtype=torch.uint8)
        workspace[:40].fill_(0xD2)  # low nibble 1, high nibble -3
        workspace[128:132] = torch.tensor([0x38, 0x40, 0x00, 0x30], dtype=torch.uint8)
        workspace[128 + 512] = 0x48

        actual = _activation_row(workspace, 128, 80, 128, torch.tensor(0.5))

        self.assertEqual(actual.tolist(), [0.5, -1.5] * 8 + [1, -3] * 8 + [0, 0] * 8
                         + [0.25, -0.75] * 8 + [2, -6] * 8)


class LaunchComparisonTests(unittest.TestCase):
    def test_different_and_missing_runtime_lowerings_do_not_count_as_matches(self):
        shape = {'kernel': 'dense', 'tile': 128}
        local = {(i, 'up'): shape for i in range(4)}
        paired = {(0, 'up'): shape, (1, 'up'): dict(shape, tile=64), (2, 'up'): shape}
        self.assertEqual([(row['layer_indices_0_based'], row['matches_runtime_plan_metadata'])
                          for row in _launch_comparison(local, paired)],
                         [([0, 2], True), ([1], False), ([3], False)])


if __name__ == '__main__':
    unittest.main()
