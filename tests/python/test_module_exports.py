"""Every module's __all__ must describe what the module actually defines.

This is a cheap structural test with a real history: four separate commits in
this project shipped a new public class or constant that worked in its own module
but vanished from ``from module import *`` because nobody added it to ``__all__``.
The fix each time was one line, and the cost was a NameError in a downstream
module's smoke test - exactly the kind of thing a machine should notice.
"""

import importlib
import pathlib
import pkgutil
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ultron_core  # noqa: E402


def _modules():
    for info in pkgutil.iter_modules(ultron_core.__path__):
        name = f"ultron_core.{info.name}"
        if info.name.startswith("_"):
            continue
        yield name, importlib.import_module(name)


class ExportTest(unittest.TestCase):
    def test_all_names_exist(self):
        for name, module in _modules():
            for exported in getattr(module, "__all__", ()):
                with self.subTest(module=name, exported=exported):
                    self.assertTrue(
                        hasattr(module, exported),
                        f"{name}.__all__ lists {exported!r} but the module does not define it",
                    )

    def test_public_names_are_exported(self):
        """Only modules that declare __all__ are held to this; the rest predate it."""
        for name, module in _modules():
            if not hasattr(module, "__all__"):
                continue
            declared = set(module.__all__)
            for attribute in dir(module):
                if attribute.startswith("_"):
                    continue
                value = getattr(module, attribute)
                if getattr(value, "__module__", name) != name:
                    continue
                if not (
                    hasattr(value, "__qualname__") or isinstance(value, (int, str, tuple, frozenset))
                ):
                    continue
                with self.subTest(module=name, attribute=attribute):
                    self.assertIn(
                        attribute,
                        declared,
                        f"{name}.{attribute} is public but missing from __all__",
                    )


if __name__ == "__main__":
    unittest.main()
