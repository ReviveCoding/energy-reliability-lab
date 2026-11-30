"""Preserve the Market contracts while normalizing path separators in one test.

The caller supplies the original module loaded from its exact project path.
The returned subclass retains the original test IDs; record this adapter's
digest and the overridden method explicitly in the portability receipt.
"""


def adapt(original_module):
    class PortableLockAndStatistics(original_module.LockAndStatistics):
        def test_lock_scope_includes_plan_and_data_contract(self):
            paths = tuple(
                name.replace("\\", "/") for name in original_module.runner.sources()
            )
            for name in [
                "plans/v15-market-time-aware-direct.md",
                "config/v15_external_contract.json",
                "config/v15_external_eligibility.json",
                "v14/market/methods.py",
            ]:
                self.assertIn(name, paths)

    original_case = original_module.LockAndStatistics
    PortableLockAndStatistics.__name__ = original_case.__name__
    PortableLockAndStatistics.__qualname__ = original_case.__qualname__
    PortableLockAndStatistics.__module__ = original_case.__module__
    return PortableLockAndStatistics
