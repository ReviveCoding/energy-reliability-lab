import unittest
from datetime import datetime, timedelta, timezone
from common.provenance import Vintage, TrainingExample, latest_available, EventIdentity


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.t = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def test_revision_unavailable_until_ingestion(self):
        old = Vintage("meter", "demand", "v1", self.t, self.t,
                      self.t, 10.0)
        new = Vintage("meter", "demand", "v2", self.t,
                      self.t + timedelta(hours=1), self.t + timedelta(hours=3), 12.0)
        self.assertEqual(latest_available([old, new], self.t + timedelta(hours=2)), old)
        self.assertEqual(latest_available([old, new], self.t + timedelta(hours=3)), new)

    def test_future_valid_forecast_is_legal(self):
        v = Vintage("weather-model", "temperature", "run", self.t+timedelta(days=1),
                    self.t-timedelta(hours=1), self.t, 8.0, "forecast")
        self.assertTrue(v.available(self.t))

    def test_label_can_postdate_origin_but_not_fit(self):
        v = Vintage("meter", "demand", "v1", self.t, self.t, self.t, 10.0)
        args = dict(origin=self.t, target_valid_at=self.t+timedelta(hours=1),
                    target_released_at=self.t+timedelta(hours=2), features=(v,))
        TrainingExample(fit_cutoff=self.t+timedelta(days=1), **args).validate()
        with self.assertRaises(ValueError):
            TrainingExample(fit_cutoff=self.t+timedelta(hours=1), **args).validate()

    def test_new_revision_not_used_as_historical_feature(self):
        v = Vintage("meter", "demand", "revised", self.t,
                    self.t+timedelta(hours=1), self.t+timedelta(hours=1), 11.0)
        example = TrainingExample(self.t, self.t+timedelta(days=1),
                                  self.t+timedelta(hours=2),
                                  self.t+timedelta(hours=3), (v,))
        with self.assertRaises(ValueError):
            example.validate()

    def test_conflicting_duplicate_is_rejected(self):
        ledger = EventIdentity()
        self.assertTrue(ledger.register("a", "digest1"))
        self.assertFalse(ledger.register("a", "digest1"))
        with self.assertRaises(ValueError):
            ledger.register("a", "digest2")

    def test_naive_timestamp_is_rejected(self):
        with self.assertRaises(ValueError):
            Vintage("s", "x", "id", datetime(2026,1,1), self.t, self.t, 0.)


if __name__ == "__main__":
    unittest.main()
