"""Preserve the Physical contracts while closing one temporary NPZ archive.

All runtime bindings come from the original test module supplied by the caller.
The returned subclass retains the original test IDs; record this adapter's
digest and the overridden method explicitly in the portability receipt.
"""


def adapt(original_module):
    run = original_module.run
    np = original_module.np
    Path = original_module.Path
    tempfile = original_module.tempfile
    patch = original_module.patch
    json = original_module.json

    class PortableContracts(original_module.Contracts):
        def test_teacher_saved_postaudit_loss_and_distinct_streams(self):
            seen = []
            original = run.rng

            def track(cfg, seed, stream):
                seen.append(stream)
                return original(cfg, seed, stream)

            with tempfile.TemporaryDirectory() as tmp, patch.object(
                run, "rng", side_effect=track
            ):
                rows = run.teacher_records(self.cfg, self.seed, self.fits[:1], Path(tmp))
                with np.load(Path(tmp) / ("seed_%d.npz" % self.seed)) as data:
                    for row in rows:
                        key = row["key"]
                        a, b, ref, y = [
                            data[key + "_" + name]
                            for name in ("gray4", "gray7", "reference", "truth")
                        ]
                        expected = []
                        for i, w in enumerate(self.cfg["weights"]):
                            deployed = ref[None, :] + data[key + "_lambdas"][
                                i, :, None
                            ] * ((1 - w) * a + w * b - ref)[None, :]
                            expected.append(np.abs(deployed - y[None, :]).mean())
                        np.testing.assert_allclose(
                            expected, json.loads(row["losses_json"]), atol=1e-14
                        )
            self.assertIn(39000, seen)
            self.assertTrue(any(35000 <= s < 36000 for s in seen))
            self.assertFalse(any(30000 <= s < 31000 or s == 40000 for s in seen))

    original_case = original_module.Contracts
    PortableContracts.__name__ = original_case.__name__
    PortableContracts.__qualname__ = original_case.__qualname__
    PortableContracts.__module__ = original_case.__module__
    return PortableContracts
