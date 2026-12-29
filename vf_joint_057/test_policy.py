"""Unit and binding checks for the published CPU entry point."""

import gzip
import importlib
import json
import pkgutil
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from . import guard57, select57, selector

ROOT = Path(__file__).resolve().parent


class TestPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(ROOT / "data" / "menus.json.gz", "rb") as f:
            cls.menus = json.load(f)

    def test_imports(self):
        for m in pkgutil.iter_modules(selector.__path__, selector.__name__ + "."):
            mod = importlib.import_module(m.name)
            self.assertEqual(Path(mod.__file__).resolve().parent, ROOT / "selector")

    def test_guard_scope(self):
        def route(affine, m, wcol, ccol):
            return guard57.choose(affine, m, 4096, 16, wcol, ccol, 0.075, select57.ALLOWANCE)[1]

        self.assertEqual(route(True, 1, 16, 64), "W")
        self.assertEqual(route(True, 16, 16, 64), "C")
        self.assertEqual(route(True, 1, 64, 64), "C")
        self.assertEqual(route(True, 1, 64, 16), "C")
        self.assertEqual(route(False, 1, 16, 64), "C")

    def test_guard_boundary(self):
        e = select57.ALLOWANCE
        self.assertEqual(guard57.choose(True, 1, 4096, 16, 16, 64, 0.025, 0.0)[1], "W")
        for offset, expected in ((-1e-10, "W"), (1e-10, "C")):
            self.assertEqual(
                guard57.choose(True, 1, 4096, 16, 16, 64, e + 0.025 + offset, e)[1], expected
            )

    def test_binding(self):
        for i, route, cols in [(19, "W", 16), (174, "C", 71)]:
            menu = self.menus[84 + i]
            pool, ballot = select57.reconstruct(menu["record"])
            rows = menu["rows"]
            bank = SimpleNamespace(record={"full": True}, pool=pool, ballot=ballot, rows=rows)

            def event(key, plan):
                row = rows[key]
                return dict(
                    key=key, plan=plan, grid=row["grid"], binary=row["objects"][plan]["sha"]
                )

            bank.event = event
            # A CPU fixture has no compile directories. Test the binding separately.
            with patch.object(select57.safety21, "check_bank", return_value=False) as check:
                choice, detail = select57.select_bank(bank)
                check.assert_called_once_with(bank)
                self.assertEqual(detail["route"], route)
                self.assertEqual(choice["grid"][1], cols)
                bank.event = lambda key, plan: dict(event(key, plan), grid=[1, 1, 1])
                with self.assertRaises(ValueError):
                    select57.select_bank(bank)

    def test_partial_inputs(self):
        with self.assertRaises(ValueError):
            select57.select_bank(SimpleNamespace(record={"full": False}))
        case = self.menus[0]
        pool, ballot = select57.reconstruct(case["record"])
        with self.assertRaises(ValueError):
            select57.select(pool, ballot, {})
        with self.assertRaises(ValueError):
            select57.select(pool, dict(ballot, space="changed"), case["rows"])

    def test_no_label_dependency(self):
        for pos in (0, 64, 68, 84 + 19, 84 + 93, 84 + 174):
            menu = self.menus[pos]
            pool, ballot = select57.reconstruct(menu["record"])
            baseline, _ = select57.select(pool, ballot, menu["rows"])
            for name in ("new_operation", "softmax", "layernorm", "falcon"):
                events, _ = select57.select(dict(pool, name=name, model=name), ballot, menu["rows"])
                self.assertEqual(baseline, events)


if __name__ == "__main__":
    unittest.main()
