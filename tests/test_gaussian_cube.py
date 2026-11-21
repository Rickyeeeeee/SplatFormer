import unittest

import torch

from utils.gaussian_cube import activate, decode_grid, grid_target, morton_grid
from utils.noise_to_gs_training import prepare_fixed_count_target


class GaussianCubeTests(unittest.TestCase):
    def test_round_trip_preserves_order_and_activations(self):
        gs = {'means': torch.tensor([[0.8, 0.2, 0.1], [0.1, 0.9, 0.4], [0.2, 0.2, 0.3]]),
              'scales': torch.zeros(3, 3), 'opacities': torch.zeros(3, 1),
              'quats': torch.tensor([[2., 0., 0., 0.]]).repeat(3, 1),
              'features_dc': torch.rand(3, 3), 'features_rest': torch.empty(3, 0, 3)}
        ordered = prepare_fixed_count_target(gs, 8, 'morton_rank')
        target = grid_target(gs, 8)
        torch.testing.assert_close(target['means'] + morton_grid(8), ordered['means'])
        actual = decode_grid(target)
        torch.testing.assert_close(actual['means'], ordered['means'])
        torch.testing.assert_close(actual['scales'], ordered['scales'])
        torch.testing.assert_close(actual['opacities'].sigmoid(), ordered['opacities'].sigmoid().clamp(1e-6, 1 - 1e-6))
        torch.testing.assert_close(actual['quats'], torch.nn.functional.normalize(ordered['quats'], dim=-1))

    def test_out_of_range_values_and_invalid_grid(self):
        gs = {'means': torch.zeros(8, 3), 'scales': torch.zeros(8, 3), 'opacities': torch.ones(8, 1) * 2,
              'quats': torch.zeros(8, 4)}
        actual = decode_grid(gs)
        self.assertTrue(all(torch.isfinite(x).all() for x in actual.values()))
        self.assertTrue(torch.equal(actual['quats'][:, 0], torch.ones(8)))
        with self.assertRaises(ValueError):
            morton_grid(10)
        with self.assertRaises(ValueError):
            activate(gs)


if __name__ == '__main__':
    unittest.main()
