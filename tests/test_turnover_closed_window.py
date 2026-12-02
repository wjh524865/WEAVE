from __future__ import annotations

import unittest

import numpy as np

from weave.features.turnover import TURNOVER_BAND_COMPONENTS, aggregate_turnover_bands, estimate_closed_window_profile
from weave.features.turnover_timeline import cohort_dtype


class TurnoverClosedWindowTest(unittest.TestCase):
    def test_fixed_band_projection_conserves_all_raw_mass(self) -> None:
        raw = np.arange(1, 17, dtype=float)[None, :]
        raw /= raw.sum(axis=1, keepdims=True)
        compressed = aggregate_turnover_bands(raw)
        self.assertEqual((1, 10), compressed.shape)
        np.testing.assert_allclose(compressed.sum(axis=1), [1.0])
        for index, components in enumerate(TURNOVER_BAND_COMPONENTS):
            self.assertAlmostEqual(compressed[0, index], raw[0, components].sum())

    def test_window_close_estimate_does_not_wait_for_max_age(self) -> None:
        records = np.zeros(1, dtype=cohort_dtype(15))
        records["segment_ordinal"] = 0
        records["birth_slot"] = [19]
        records["request_count"] = records["born_pages"] = [100]
        records["invalidated"][0, 0] = 80
        profile = estimate_closed_window_profile(
            records,
            population=1,
            start=0,
            end=20,
            as_of=20,
        )
        # The birth at slot 19 contributes age-0 risk at close; it is not
        # forced to wait another 1.5 WSS before the estimate is publishable.
        np.testing.assert_allclose(profile.raw_distribution[0, [0, -1]], [0.8, 0.2])
        self.assertTrue(profile.age_supported[0, 0])
        self.assertFalse(profile.age_supported[0, -1])
        np.testing.assert_allclose(profile.band_distribution.sum(axis=1), [1.0])


if __name__ == "__main__":
    unittest.main()
