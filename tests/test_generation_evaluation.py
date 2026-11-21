import unittest

import torch

from utils.generation_evaluation import distance_summary, pairwise_attribute_mse
from utils.gs_normalization import STATISTIC_KEYS
from utils.noise_to_gs_training import attribute_mse


class GenerationEvaluationTest(unittest.TestCase):
    def test_pairwise_matches_training_loss_with_chunks(self):
        generator = torch.Generator().manual_seed(9)
        shapes = {'means': (5, 3), 'scales': (5, 3), 'opacities': (5, 1),
                  'quats': (5, 4), 'features_dc': (5, 3), 'features_rest': (5, 0, 3)}
        left = {k: torch.randn((3,) + shape, generator=generator) for k, shape in shapes.items()}
        right = {k: torch.randn((4,) + shape, generator=generator) for k, shape in shapes.items()}
        right = {k: torch.cat((v[:1], left[k][:1], v[2:])) for k, v in right.items()}
        weights = {'means': 2.0, 'quats': 0.0}
        total, parts = pairwise_attribute_mse(left, right, weights, chunk_size=2)
        for i in range(3):
            for j in range(4):
                expected, attrs, _ = attribute_mse({k: left[k][i] for k in STATISTIC_KEYS},
                                                   {k: right[k][j] for k in STATISTIC_KEYS}, weights)
                self.assertAlmostEqual(total[i, j].item(), expected.item(), places=5)
                for k in STATISTIC_KEYS:
                    self.assertAlmostEqual(parts[k][i, j].item(), attrs[k].item(), places=5)
        self.assertAlmostEqual(total[0, 1].item(), 0.0, places=7)

    def test_rank_order_changes_distance(self):
        tensors = {k: torch.zeros(1, 3, 1) for k in STATISTIC_KEYS}
        tensors["means"][0, :, 0] = torch.tensor([0.0, 1.0, 3.0])
        permuted = {k: v[:, [2, 1, 0]] for k, v in tensors.items()}
        distance, _ = pairwise_attribute_mse(tensors, permuted)
        self.assertGreater(distance.item(), 0.0)

    def test_self_exclusion_and_summary(self):
        tensors = {k: torch.randn(3, 2, 3) for k in STATISTIC_KEYS}
        matrix, _ = pairwise_attribute_mse(tensors, tensors, chunk_size=1)
        matrix.fill_diagonal_(float('inf'))
        self.assertTrue(torch.isfinite(matrix.min(dim=1).values).all())
        self.assertEqual(distance_summary(matrix)['count'], 6)
        self.assertEqual(distance_summary(torch.tensor([float('inf')]))['count'], 0)


if __name__ == '__main__':
    unittest.main()
