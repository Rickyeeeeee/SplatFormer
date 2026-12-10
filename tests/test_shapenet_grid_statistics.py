"""Dataset-wide cube statistics and trainer compatibility checks."""

from contextlib import redirect_stderr, redirect_stdout
import copy
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import torch

with mock.patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1] / 'DataGenerator'), *sys.path]):
    import preprocess_shapenet as preprocessing

from dataset import gs_io
from dataset.gs_processing import GaussianProcessor
from utils.gaussian_cube import GridStandardizer, grid_target, validate_grid_statistics
from utils.gs_normalization import STATISTIC_KEYS
from utils.noise_to_gs_training import prepare_fixed_count_target


class ShapeNetGridStatisticsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.base = self.root / 'shapenet' / '128'
        self.base.mkdir(parents=True)
        self.names = ['category/second', 'category/first']
        self.write_manifest(self.names)
        self.save_scene(self.names[0], 5, 0.1)
        self.save_scene(self.names[1], 12, 0.8)

    def write_manifest(self, names):
        (self.base / 'train_scenes.csv').write_text('scene_id\n' + ''.join(f'{name}\n' for name in names))

    def save_scene(self, scene, count, color, step=9, sh_channels=0):
        generator = torch.Generator().manual_seed(count)
        splats = {'means': torch.randn(count, 3, generator=generator), 'scales': torch.full((count, 3), -3.),
                  'opacities': torch.linspace(-2, 2, count), 'quats': torch.tensor([[2., 0., 0., 0.]]).repeat(count, 1),
                  'sh0': torch.full((count, 1, 3), color), 'shN': torch.zeros(count, sh_channels, 3)}
        path = self.base / 'gsplat' / scene / 'ckpts' / f'ckpt_{step}_rank0.pt'
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'splats': splats}, path)
        return path

    def generate(self, count=8, outlier=3.0):
        with redirect_stderr(io.StringIO()):
            return preprocessing.calculate_grid_statistics(self.root, 128, count, outlier)

    def run_main(self, *extra):
        with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
            return preprocessing.main(['--gs-dataset-root', str(self.root), '--grid-statistics-only',
                                       '--grid-gs-count', '8', *extra])

    def test_moments_match_training_targets_and_standardizer_round_trip(self):
        document = self.generate()
        self.assertEqual(document['grid_config']['scene_ids'], self.names)
        self.assertEqual(document['summary']['training_scenes'], 2)
        self.assertEqual([document['scenes'][name]['selected_gaussian_count'] for name in self.names], [5, 8])
        processor = GaussianProcessor(3.0, 8)
        targets, normalized = [], []
        for name in self.names:
            raw, _ = gs_io.load_gsplat(self.base / 'gsplat' / name)
            selected, _ = processor.process_native(raw)
            normalized.append(prepare_fixed_count_target(selected, 8))
            targets.append(grid_target(selected, 8))
        for key, stored_key in STATISTIC_KEYS.items():
            values = torch.cat([target[key] for target in targets]).double()
            moments = document['aggregate']['normalized']['output'][stored_key]
            if values.numel() == 0:
                self.assertEqual(moments, {'mean': [], 'variance': [], 'std': []})
                continue
            for statistic, expected in (('mean', values.mean(0)), ('variance', values.var(0, unbiased=False))):
                actual = torch.tensor(moments[statistic], dtype=torch.float64)
                torch.testing.assert_close(actual.reshape(expected.shape), expected)
        path = self.root / 'statistics.json'
        path.write_text(json.dumps(document))
        standardizer = GridStandardizer(path, sh_degree=0)
        for ordered in normalized:
            decoded = standardizer.decode(standardizer.encode(ordered))
            for key in ('means', 'scales', 'features_dc'):
                torch.testing.assert_close(decoded[key], ordered[key])
            torch.testing.assert_close(decoded['opacities'].sigmoid(), ordered['opacities'].sigmoid().clamp(1e-6, 1 - 1e-6))
            torch.testing.assert_close(decoded['quats'], torch.nn.functional.normalize(ordered['quats'], dim=-1))

    def test_full_manifest_includes_scenes_beyond_1000(self):
        names = [f'category/{index}' for index in range(1001)]
        self.write_manifest(names)
        raw, checkpoint = gs_io.load_gsplat(self.base / 'gsplat' / self.names[0])
        with mock.patch.object(gs_io, 'load_gsplat', return_value=(raw, checkpoint)) as load:
            document = self.generate()
        self.assertEqual(load.call_count, 1001)
        self.assertEqual(document['grid_config']['scene_ids'], names)
        self.assertIn(names[-1], document['scenes'])
        self.assertEqual(document['aggregate']['normalized']['scene_count'], 1001)

    def test_subset_coverage_and_incompatible_metadata(self):
        document = self.generate()
        args = ([self.names[-1]], 8, 3.0, self.base / 'gsplat', 'morton_rank')
        validate_grid_statistics(document, *args)
        with self.assertRaises(ValueError):
            validate_grid_statistics(document, *args[:-1], 'current')
        with self.assertRaises(ValueError):
            validate_grid_statistics(document, ['absent'], *args[1:])
        for key, value in (('representation', 'raw'), ('count', 27), ('outlier_ndevs', 0),
                           ('splat_dir', '/different'), ('grid_bounds', [-1, 1]), ('padding', 'other')):
            changed = copy.deepcopy(document)
            changed['grid_config'][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_grid_statistics(changed, *args)
        document['config']['dataset_split'] = 'test'
        with self.assertRaises(ValueError):
            validate_grid_statistics(document, *args)
        with self.assertRaises(ValueError):
            validate_grid_statistics({'aggregate': {}}, *args)

    def test_filtering_happens_before_fixed_count_selection(self):
        self.write_manifest(self.names[:1])
        path = self.save_scene(self.names[0], 14, 0.1)
        splats = torch.load(path, weights_only=True)['splats']
        splats['means'] = torch.arange(14, dtype=torch.float32).unsqueeze(1).repeat(1, 3)
        splats['means'][0] = float('nan')
        splats['means'][1] = 100000
        splats['sh0'] = torch.arange(14, dtype=torch.float32).reshape(14, 1, 1).repeat(1, 1, 3)
        torch.save({'splats': splats}, path)
        document = self.generate()
        self.assertEqual(document['scenes'][self.names[0]]['selected_gaussian_count'], 8)
        self.assertEqual(document['aggregate']['normalized']['output']['sh0']['mean'], [5.5] * 3)

    def test_grid_only_preserves_existing_preprocessing_outputs_without_images(self):
        paths = [self.base / name for name in ('train_scenes.csv', 'val_scenes.csv', 'test_scenes.csv', 'gs_statistics.json')]
        paths.append(self.root / 'shapenet' / 'gen_data.json')
        for path in paths[1:]:
            path.write_text('existing content')
        before = {path: path.read_bytes() for path in paths}
        self.assertEqual(self.run_main(), 0)
        for path in paths:
            self.assertEqual(path.read_bytes(), before[path])
        document = json.loads((self.base / 'grid_statistics.json').read_text())
        self.assertEqual(document['status'], 'complete')
        self.assertFalse((self.root / 'shapenet' / '128' / 'colmap').exists())

    def test_latest_checkpoint_and_nonempty_sh_channels(self):
        for name in self.names:
            path = self.save_scene(name, 5, 0.9, step=10, sh_channels=1)
        document = self.generate()
        self.assertEqual(document['scenes'][self.names[-1]]['checkpoint'], str(path))
        torch.testing.assert_close(torch.tensor(document['aggregate']['normalized']['output']['sh0']['mean']), torch.full((3,), 0.9))
        output = self.root / 'custom.json'
        self.assertEqual(self.run_main('--grid-statistics-output', str(output)), 0)
        standardizer = GridStandardizer(output)
        self.assertEqual(standardizer.means['features_rest'].shape, (1, 3))

    def test_failures_preserve_previous_statistics_and_identify_scene(self):
        output = self.base / 'grid_statistics.json'
        output.write_text('previous statistics')
        bad = self.base / 'gsplat' / self.names[-1] / 'ckpts' / 'ckpt_9_rank0.pt'
        for failure in ('unreadable', 'zero_quaternions', 'nonfinite_activation', 'empty_selection', 'shape_mismatch'):
            self.save_scene(self.names[-1], 12, 0.8)
            splats = torch.load(bad, weights_only=True)['splats']
            if failure == 'unreadable':
                bad.write_bytes(b'broken')
            else:
                if failure == 'zero_quaternions':
                    splats['quats'].zero_()
                elif failure == 'nonfinite_activation':
                    splats['scales'].fill_(1000)
                elif failure == 'empty_selection':
                    splats['means'].fill_(float('nan'))
                else:
                    splats['shN'] = torch.zeros(12, 1, 3)
                torch.save({'splats': splats}, bad)
            with self.subTest(failure=failure):
                with self.assertRaisesRegex(RuntimeError, self.names[-1]):
                    self.generate()
                self.assertEqual(self.run_main(), 1)
                self.assertEqual(output.read_text(), 'previous statistics')
        bad.unlink()
        self.assertEqual(self.run_main(), 1)
        self.assertEqual(output.read_text(), 'previous statistics')

    def test_duplicate_and_empty_manifests(self):
        for names in ([], [self.names[0], self.names[0]]):
            with self.subTest(names=names):
                self.write_manifest(names)
                self.assertEqual(self.run_main(), 1)
                self.assertFalse((self.base / 'grid_statistics.json').exists())

    def test_invalid_cli_arguments(self):
        for extra in (['--grid-gs-count', '10'], ['--grid-gs-count', '-8'],
                      ['--grid-remove-outlier-ndevs', 'nan'], ['--grid-remove-outlier-ndevs', '-1'],
                      ['--skip-statistics'], ['--resolutions', '64', '128', '--grid-statistics-output', 'out.json']):
            with self.subTest(extra=extra), self.assertRaises(SystemExit) as error:
                self.run_main(*extra)
            self.assertEqual(error.exception.code, 2)

    def test_multiple_resolutions_write_separate_dataset_files(self):
        shutil.copytree(self.base, self.root / 'shapenet' / '64')
        self.assertEqual(self.run_main('--resolutions', '64', '128'), 0)
        for resolution in (64, 128):
            path = self.root / 'shapenet' / str(resolution) / 'grid_statistics.json'
            self.assertEqual(json.loads(path.read_text())['config']['resolution'], resolution)

    def test_serialization_failure_preserves_previous_file(self):
        output = self.base / 'grid_statistics.json'
        output.write_text('previous statistics')
        before = set(self.base.iterdir())
        with mock.patch.object(preprocessing.json, 'dump', side_effect=ValueError('serialization failed')):
            self.assertEqual(self.run_main(), 1)
        self.assertEqual(output.read_text(), 'previous statistics')
        self.assertEqual(set(self.base.iterdir()), before)

    def test_direct_script_execution(self):
        script = Path(preprocessing.__file__).resolve()
        result = subprocess.run([sys.executable, str(script), '--gs-dataset-root', str(self.root),
                                 '--grid-statistics-only', '--grid-gs-count', '8'], cwd=self.root,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.base / 'grid_statistics.json').is_file())


if __name__ == '__main__':
    unittest.main()
