"""Load a PyTorch checkpoint without executing pickled code: torch/collections/numpy reconstructors are allowed,
every other global becomes an inert stub that only stores its state."""
import collections
import pickle
import types

import torch

ALLOW = ("torch", "collections", "numpy", "builtins", "_codecs")


class Stub:
    def __init__(self, *a, **k):
        self._args = a

    def __setstate__(self, s):
        self.__dict__["_state"] = s

    def __repr__(self):
        return f"Stub({self.__dict__.get('_name')}, {self.__dict__.get('_state')!r})"[:4000]


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.split(".")[0] in ALLOW and not (module == "builtins" and name in ("eval", "exec", "getattr", "__import__", "open", "compile")):
            return super().find_class(module, name)
        return type(name, (Stub,), {"_name": f"{module}.{name}"})


safe_pickle = types.ModuleType("safe_pickle")
safe_pickle.Unpickler = SafeUnpickler
safe_pickle.load = lambda f, **k: SafeUnpickler(f, **k).load()
safe_pickle.__name__ = "safe_pickle"


def load(path):
    return torch.load(path, map_location="cpu", pickle_module=safe_pickle, weights_only=False)
