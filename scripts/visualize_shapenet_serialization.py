#!/usr/bin/env python3
"""Inspect ShapeNet Gaussian Morton serialization in an interactive Viser viewer."""

import argparse
import colorsys
from pathlib import Path
import sys
import threading
import time

import gin
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataset.GS_SR import SplatFactoSRDataset
from utils.noise_to_gs_training import prepare_fixed_count_target, select_available_scenes
from utils.spatial_coordinates import morton_order


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/dataset/shapenet-sr.gin"))
    parser.add_argument("--gin_param", action="append", default=[])
    parser.add_argument("--splat_dir", type=Path, required=True)
    parser.add_argument("--scene_name", default="", help="Initial scene ID; defaults to the first available scene.")
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument("--gs_count", type=int, default=4096)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8085)
    parser.add_argument("--point_size", type=float, default=0.005)
    parser.add_argument("--dry_run", action="store_true", help="Load the initial scene without starting the server.")
    args = parser.parse_args(argv)
    if args.gs_count < 1 or not np.isfinite(args.point_size) or args.point_size <= 0:
        parser.error("gs_count and point_size must be positive")
    return args


def load_dataset(args):
    gin.clear_config()
    gin.parse_config_file(str(args.config), skip_unknown=True)
    if args.gin_param:
        gin.parse_config("\n".join(args.gin_param))
    dataset = SplatFactoSRDataset.from_gin_scope(
        f"{args.split}_dataset", max_gs_num=args.gs_count, load_src_gs=False,
        load_tgt_gs=True, load_src_images=False, load_tgt_images=False, split_across_gpus=False,
    )
    if dataset.src_resolution != dataset.tgt_resolution:
        raise ValueError("ShapeNet serialization requires equal source and target resolutions")
    select_available_scenes(dataset, args.splat_dir)
    return dataset


def load_serialization(dataset, scene_name):
    scene = dataset.load_scene(dataset.scene_index(scene_name), sample_views=False)
    gaussians = scene["data"][dataset.tgt_resolution]["gs_params"]
    real_count = len(gaussians["means"])
    # Match training padding before sorting and retain which sequence slots are padding.
    padded = prepare_fixed_count_target(gaussians, dataset.max_gs_num, "current")
    order = morton_order(padded["means"])
    return padded["means"][order].cpu().numpy(), (order >= real_count).cpu().numpy(), real_count


def sequence_colors(count):
    return np.round(np.asarray([colorsys.hsv_to_rgb(0.75 * (1 - i / max(count - 1, 1)), 0.85, 1.0)
                                for i in range(count)]) * 255).astype(np.uint8)


class SerializationViewer:
    def __init__(self, args, dataset, scene_name, initial_scene):
        import viser

        self.dataset = dataset
        self.scene_name = scene_name
        self.points, self.padding, self.real_count = initial_scene
        self.colors = sequence_colors(dataset.max_gs_num)
        self.lock = threading.RLock()
        self.server = viser.ViserServer(host=args.host, port=args.port)
        self.server.scene.set_up_direction("+z")
        self.point_handle = self.line_handle = None
        gui = self.server.gui
        self.status = gui.add_markdown("")
        self.scene_selector = gui.add_dropdown("Scene", tuple(entry["scene_name"] for entry in dataset.folders), initial_value=scene_name)
        self.start = gui.add_number("First rank", initial_value=0, min=0, max=dataset.max_gs_num - 1, step=1)
        self.end = gui.add_number("Last rank (inclusive)", initial_value=dataset.max_gs_num - 1, min=0, max=dataset.max_gs_num - 1, step=1)
        self.show_padding = gui.add_checkbox("Show padding (white)", initial_value=True)
        self.show_lines = gui.add_checkbox("Connect consecutive ranks", initial_value=False)
        self.point_size = gui.add_number("Point size", initial_value=args.point_size, min=1e-6, step=0.001)
        bar = np.broadcast_to(self.colors[np.linspace(0, len(self.colors) - 1, 256).astype(int)][None], (16, 256, 3)).copy()
        gui.add_image(bar, label="Morton rank: first → last", format="png")
        self.scene_selector.on_update(self.change_scene)
        for control in (self.start, self.end, self.show_padding, self.show_lines, self.point_size):
            control.on_update(self.refresh)
        self.refresh(None)

    def change_scene(self, _event):
        with self.lock:
            requested = self.scene_selector.value
            if requested == self.scene_name:
                return
            self.status.content = f"Loading `{requested}`…"
            try:
                scene = load_serialization(self.dataset, requested)
            except Exception as error:
                self.status.content = f"Could not load `{requested}`: {error}"
                self.scene_selector.value = self.scene_name
                return
            self.points, self.padding, self.real_count = scene
            self.scene_name = requested
            self.start.value = 0
            self.end.value = len(self.points) - 1
            self.refresh(None)

    def refresh(self, _event):
        with self.lock:
            start, end = int(self.start.value), int(self.end.value)
            if start > end:
                self.status.content = "First rank must be at most the last rank."
                return
            indices = np.arange(start, end + 1)
            if not self.show_padding.value:
                indices = indices[~self.padding[indices]]
            colors = self.colors[indices].copy()
            colors[self.padding[indices]] = 255
            if self.point_handle is not None:
                self.point_handle.remove()
            if self.line_handle is not None:
                self.line_handle.remove()
                self.line_handle = None
            self.point_handle = self.server.scene.add_point_cloud(
                "/serialization/points", points=self.points[indices], colors=colors,
                point_size=float(self.point_size.value), point_shape="circle",
            )
            if self.show_lines.value and len(indices) > 1:
                adjacent = indices[1:] == indices[:-1] + 1
                pairs = np.stack((indices[:-1][adjacent], indices[1:][adjacent]), axis=1)
                if len(pairs):
                    line_colors = self.colors[pairs].copy()
                    line_colors[self.padding[pairs]] = 255
                    self.line_handle = self.server.scene.add_line_segments(
                        "/serialization/path", points=self.points[pairs], colors=line_colors, line_width=1.5,
                    )
            self.status.content = (f"**{self.scene_name}** · {self.real_count:,} real · "
                                   f"{len(self.points) - self.real_count:,} padded  \n"
                                   f"Ranks **{start:,}–{end:,}** · {len(indices):,} displayed")


def main(argv=None):
    args = parse_args(argv)
    dataset = load_dataset(args)
    scene_name = args.scene_name or dataset.folders[0]["scene_name"]
    scene = load_serialization(dataset, scene_name)
    print(f"{scene_name}: {scene[2]} real, {len(scene[0]) - scene[2]} padded Gaussians", flush=True)
    if args.dry_run:
        return
    viewer = SerializationViewer(args, dataset, scene_name, scene)
    print(f"Viser server running at http://{args.host}:{args.port}", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        viewer.server.stop()


if __name__ == "__main__":
    main()
