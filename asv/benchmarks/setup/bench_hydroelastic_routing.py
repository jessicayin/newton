# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import gc

import warp as wp

wp.config.enable_backward = False
wp.config.log_level = wp.LOG_WARNING

import newton


class HydroelasticRequiredShapes:
    """Measure collision setup and detection with two required shapes among hydroelastic objects."""

    params = ([1, 8], [False, True])
    param_names = ["object_count", "required"]
    number = 1
    repeat = 3
    world_count = 256

    def setup(self, object_count, required):
        if wp.get_cuda_device_count() == 0:
            raise NotImplementedError("Hydroelastic contact requires CUDA")
        world = newton.ModelBuilder()
        cfg = world.ShapeConfig(is_hydroelastic=True, sdf_max_resolution=16, gap=0.0)
        pad_cfg = cfg.copy()
        pad_cfg.hydroelastic_required = required
        for i in range(object_count):
            body = world.add_body(xform=wp.transform((i * 0.05, 0.0, 0.0), wp.quat_identity()))
            world.add_shape_box(body, hx=0.02, hy=0.02, hz=0.02, cfg=cfg)
        # The pads overlap the first object; neighbouring objects stay apart.
        for y in (-0.03, 0.03):
            body = world.add_body(xform=wp.transform((0.0, y, 0.0), wp.quat_identity()))
            world.add_shape_box(body, hx=0.01, hy=0.015, hz=0.01, cfg=pad_cfg)
        builder = newton.ModelBuilder()
        builder.replicate(world, self.world_count)
        self.model = builder.finalize()
        self.state = self.model.state()
        self.pipeline = newton.CollisionPipeline(self.model)
        self.contacts = self.pipeline.contacts()
        self.pipeline.collide(self.state, self.contacts)
        gc.collect()
        wp.synchronize_device(self.model.device)

    def time_construct(self, object_count, required):
        self.pipeline = newton.CollisionPipeline(self.model)
        wp.synchronize_device(self.model.device)

    def time_collide(self, object_count, required):
        self.pipeline.collide(self.state, self.contacts)
        wp.synchronize_device(self.model.device)
