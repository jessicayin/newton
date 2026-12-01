# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import newton
from newton.geometry import HydroelasticSDF
from newton.tests.unittest_utils import get_selected_cuda_test_devices


class TestHydroelasticWorldCapacity(unittest.TestCase):
    def test_overflow_stays_in_its_world(self):
        """A world that exceeds its quotas loses contacts alone and stays reported across graph replays."""
        devices = get_selected_cuda_test_devices()
        if not devices:
            self.skipTest("Hydroelastic contacts require CUDA")
        device = devices[0]

        # Each world holds one touching pair of boxes and a third box out of reach.
        world = newton.ModelBuilder()
        cfg = world.ShapeConfig(
            is_hydroelastic=True, kh=1e8, gap=0.0, sdf_target_voxel_size=0.002, sdf_narrow_band_range=(-0.01, 0.01)
        )
        for x in (0.0, 0.015, 0.06):
            body = world.add_body(xform=wp.transform(wp.vec3(x, 0.0, 0.0)))
            world.add_shape_box(body, hx=0.01, hy=0.01, hz=0.01, cfg=cfg)
        builder = newton.ModelBuilder()
        builder.replicate(world, 3)
        model = builder.finalize(device=device)
        state = model.state()
        sparse = state.body_q.numpy()
        # Moving the third box of world 0 onto the pair multiplies that world's demand.
        crowded = sparse.copy()
        crowded[2, 0] = 0.015

        def pipeline(**config):
            return newton.CollisionPipeline(
                model,
                deterministic=True,
                rigid_contact_max=3000,
                sdf_hydroelastic_config=HydroelasticSDF.Config(**config),
            )

        def other_worlds(contacts):
            n = int(contacts.rigid_contact_count.numpy()[0])
            fields = (contacts.rigid_contact_shape0, contacts.rigid_contact_point0, contacts.rigid_contact_normal)
            rows = np.column_stack([field.numpy()[:n].reshape(n, -1) for field in fields])
            return rows[rows[:, 0] >= 3]

        bits = newton.CollisionPipeline.OverflowBits
        hydroelastic = int(bits.HYDROELASTIC_WORK | bits.HYDROELASTIC_FACES)

        reference = pipeline(per_world_capacity=True)
        contacts = reference.contacts()
        reference.collide(state, contacts)
        reference.check_capacity()
        expected = other_worlds(contacts)
        self.assertGreater(len(expected), 0)
        usage = float(reference.hydroelastic_sdf.world_peak_usage.numpy().max())
        self.assertTrue(0.0 < usage < 0.5)

        # Quotas with some headroom over the sparse demand.
        fitted = pipeline(per_world_capacity=True, buffer_fraction=1.5 * usage)
        contacts = fitted.contacts()
        with wp.ScopedCapture(device=device) as capture:
            fitted.collide(state, contacts)
        fitted.check_capacity()

        state.body_q.assign(crowded)
        wp.capture_launch(capture.graph)
        overflow = fitted.overflow.numpy()
        self.assertTrue(overflow[0] & hydroelastic)
        self.assertEqual(overflow[0] & ~hydroelastic, 0)
        np.testing.assert_array_equal(overflow[1:], 0)
        np.testing.assert_allclose(other_worlds(contacts), expected, rtol=1e-5, atol=1e-6)
        self.assertGreater(fitted.hydroelastic_sdf.world_peak_usage.numpy()[0].max(), 1.0)

        # A later step that fits does not withdraw the report.
        state.body_q.assign(sparse)
        wp.capture_launch(capture.graph)
        with self.assertRaisesRegex(RuntimeError, "HYDROELASTIC_.* in 1 of 4 worlds"):
            fitted.check_capacity()
        with wp.ScopedCapture(device=device) as clear:
            fitted.clear_overflow(wp.array([True, False, False, False], dtype=wp.bool, device=device))
        wp.capture_launch(clear.graph)
        fitted.check_capacity()

        # Without quotas the same overflow cannot be attributed to a world.
        shared = pipeline(buffer_fraction=1.5 * usage)
        state.body_q.assign(crowded)
        shared.collide(state, shared.contacts())
        self.assertTrue(np.all(shared.overflow.numpy() & hydroelastic))

    def test_config_positional_fields(self):
        """The new option does not shift the existing positional ``Config`` fields."""
        config = HydroelasticSDF.Config(True, True, 0.5)
        self.assertEqual(config.buffer_fraction, 0.5)
        self.assertFalse(config.per_world_capacity)


if __name__ == "__main__":
    unittest.main(verbosity=2)
