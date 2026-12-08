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
from utils.gaussian_viewer import GsplatBackgroundRenderer, _validate_gsplat_available
from utils.noise_to_gs_training import prepare_fixed_count_target
from utils.spatial_coordinates import morton_order


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/dataset/shapenet-sr.gin"))
    parser.add_argument("--gin_param", action="append", default=[])
    parser.add_argument("--splat_dir", type=Path, required=True)
    parser.add_argument("--scene_name", default="", help="Initial scene ID; defaults to the first listed scene.")
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument("--gs_count", type=int, default=4096)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8085)
    parser.add_argument("--point_size", type=float, default=0.005)
    parser.add_argument("--initial_view_mode", choices=("pointcloud", "gsplat"), default="pointcloud")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--render_height", type=int, default=720)
    parser.add_argument("--render_interval", type=float, default=0.05)
    parser.add_argument("--near_plane", type=float, default=0.01)
    parser.add_argument("--far_plane", type=float, default=100.0)
    parser.add_argument("--radius_clip", type=float, default=0.0)
    parser.add_argument("--eps2d", type=float, default=0.3)
    parser.add_argument("--rasterize_mode", choices=("classic", "antialiased"), default="classic")
    parser.add_argument("--background", type=float, nargs=3, default=(0.0, 0.0, 0.0))
    parser.add_argument("--dry_run", action="store_true", help="Load the initial scene without starting the server.")
    args = parser.parse_args(argv)
    numeric = (args.point_size, args.render_interval, args.near_plane, args.far_plane, args.radius_clip, args.eps2d, *args.background)
    if args.gs_count < 1 or not np.isfinite(numeric).all() or args.point_size <= 0 or args.render_interval < 0 or args.render_height <= 0:
        parser.error("Invalid Gaussian count or rendering settings")
    if args.near_plane <= 0 or args.far_plane <= args.near_plane or args.radius_clip < 0 or args.eps2d <= 0:
        parser.error("Invalid clipping planes, radius clip, or eps2d")
    if min(args.background) < 0 or max(args.background) > 1:
        parser.error("Background components must be in [0, 1]")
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
    # Resolve paths without checking checkpoints until a scene is selected.
    for entry in dataset.folders:
        entry["resolution_paths"][dataset.tgt_resolution]["gsplat_dir"] = str(args.splat_dir / entry["scene_name"])
    return dataset


def load_serialization(dataset, scene_name):
    scene = dataset.load_scene(dataset.scene_index(scene_name), sample_views=False)
    gaussians = scene["data"][dataset.tgt_resolution]["gs_params"]
    real_count = len(gaussians["means"])
    # Match training padding before sorting and retain which sequence slots are padding.
    padded = prepare_fixed_count_target(gaussians, dataset.max_gs_num, "current")
    order = morton_order(padded["means"])
    return {key: value[order].cpu() for key, value in padded.items()}, (order >= real_count).cpu().numpy(), real_count


def sequence_colors(count):
    return np.round(np.asarray([colorsys.hsv_to_rgb(0.75 * (1 - i / max(count - 1, 1)), 0.85, 1.0)
                                for i in range(count)]) * 255).astype(np.uint8)


class SerializationViewer:
    def __init__(self, args, dataset, scene_name, initial_scene):
        import viser

        self.args, self.dataset = args, dataset
        self.scene_name = scene_name
        self.gaussians, self.padding, self.real_count = initial_scene
        self.points = self.gaussians["means"].numpy()
        self.colors = sequence_colors(dataset.max_gs_num)
        self.lock = threading.RLock()
        self.server = viser.ViserServer(host=args.host, port=args.port)
        self.server.scene.set_up_direction("+z")
        self.state = {"view_mode": args.initial_view_mode}
        render_cfg = {"device": args.device, "height": args.render_height, "interval": args.render_interval,
                      "near_plane": args.near_plane, "far_plane": args.far_plane, "radius_clip": args.radius_clip,
                      "eps2d": args.eps2d, "rasterize_mode": args.rasterize_mode,
                      "background": np.asarray(args.background, dtype=np.float32)}
        self.renderer = GsplatBackgroundRenderer(self.server, self.gaussians, self.state, render_cfg)
        self.point_handle = self.line_handle = None
        gui = self.server.gui
        self.status = gui.add_markdown("")
        self.scene_selector = gui.add_dropdown("Scene", tuple(entry["scene_name"] for entry in dataset.folders), initial_value=scene_name)
        self.view_mode = gui.add_dropdown("Rendering", ("Point cloud", "GSplat background"),
                                          initial_value="Point cloud" if args.initial_view_mode == "pointcloud" else "GSplat background")
        self.gs_color = gui.add_dropdown("GS colors", ("Original", "Morton rank"), initial_value="Original")
        self.start = gui.add_number("First rank", initial_value=0, min=0, max=dataset.max_gs_num - 1, step=1)
        self.end = gui.add_number("Last rank (inclusive)", initial_value=dataset.max_gs_num - 1, min=0, max=dataset.max_gs_num - 1, step=1)
        self.show_padding = gui.add_checkbox("Show padding (white)", initial_value=True)
        self.show_lines = gui.add_checkbox("Connect consecutive ranks", initial_value=False)
        self.point_size = gui.add_number("Point size", initial_value=args.point_size, min=1e-6, step=0.001)
        bar = np.broadcast_to(self.colors[np.linspace(0, len(self.colors) - 1, 256).astype(int)][None], (16, 256, 3)).copy()
        gui.add_image(bar, label="Morton rank: first → last", format="png")
        self.scene_selector.on_update(self.change_scene)
        self.view_mode.on_update(self.change_view_mode)
        self.gs_color.on_update(self.refresh)
        for control in (self.start, self.end, self.show_padding, self.show_lines, self.point_size):
            control.on_update(self.refresh)
        self.server.on_client_connect(self.on_client_connect)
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
            self.gaussians, self.padding, self.real_count = scene
            self.points = self.gaussians["means"].numpy()
            self.scene_name = requested
            self.start.value = 0
            self.end.value = len(self.points) - 1
            self.refresh(None)

    def change_view_mode(self, _event):
        requested = "gsplat" if self.view_mode.value == "GSplat background" else "pointcloud"
        if requested == "gsplat":
            try:
                _validate_gsplat_available(self.args.device)
            except RuntimeError as error:
                self.view_mode.value = "Point cloud"
                self.status.content = f"GSplat unavailable: {error}"
                return
        self.state["view_mode"] = requested
        if requested == "pointcloud":
            self.renderer.clear_all()
        self.refresh(None)

    def on_client_connect(self, client):
        @client.camera.on_update
        def _(_camera):
            self.renderer.render_client(client)
        if self.state["view_mode"] == "gsplat":
            self.renderer.render_client(client, force=True)

    def refresh(self, _event):
        with self.lock:
            start, end = int(self.start.value), int(self.end.value)
            if start > end:
                self.status.content = "First rank must be at most the last rank."
                return
            indices = np.arange(start, end + 1)
            real_indices = indices[~self.padding[indices]]
            selected = {key: value[real_indices] for key, value in self.gaussians.items()}
            gs_colors = self.colors[real_indices] if self.gs_color.value == "Morton rank" else None
            self.renderer.update_scene(selected, gs_colors)
            if not self.show_padding.value:
                indices = indices[~self.padding[indices]]
            colors = self.colors[indices].copy()
            colors[self.padding[indices]] = 255
            if self.point_handle is not None:
                self.point_handle.remove()
            if self.line_handle is not None:
                self.line_handle.remove()
                self.line_handle = None
            point_mode = self.state["view_mode"] == "pointcloud"
            self.point_handle = self.server.scene.add_point_cloud(
                "/serialization/points", points=self.points[indices], colors=colors,
                point_size=float(self.point_size.value), point_shape="circle", visible=point_mode,
            )
            if point_mode and self.show_lines.value and len(indices) > 1:
                adjacent = indices[1:] == indices[:-1] + 1
                pairs = np.stack((indices[:-1][adjacent], indices[1:][adjacent]), axis=1)
                if len(pairs):
                    line_colors = self.colors[pairs].copy()
                    line_colors[self.padding[pairs]] = 255
                    self.line_handle = self.server.scene.add_line_segments(
                        "/serialization/path", points=self.points[pairs], colors=line_colors, line_width=1.5,
                    )
            if not point_mode:
                self.renderer.render_all()
            self.status.content = (f"**{self.scene_name}** · {self.real_count:,} real · "
                                   f"{len(self.points) - self.real_count:,} padded  \n"
                                   f"Ranks **{start:,}–{end:,}** · "
                                   f"{len(indices) if point_mode else len(real_indices):,} displayed")


def main(argv=None):
    args = parse_args(argv)
    dataset = load_dataset(args)
    scene_name = args.scene_name or dataset.folders[0]["scene_name"]
    scene = load_serialization(dataset, scene_name)
    print(f"{scene_name}: {scene[2]} real, {len(scene[0]['means']) - scene[2]} padded Gaussians", flush=True)
    if args.dry_run:
        return
    if args.initial_view_mode == "gsplat":
        _validate_gsplat_available(args.device)
    viewer = SerializationViewer(args, dataset, scene_name, scene)
    print(f"Viser server running at http://{args.host}:{args.port}", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        viewer.server.stop()


if __name__ == "__main__":
    main()
