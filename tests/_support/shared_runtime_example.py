from importlib.util import module_from_spec, spec_from_file_location

from tests._support.paths import ROOT

example = spec_from_file_location("shared_runtime_example", ROOT / "examples/shared_runtime.py")

assert example is not None and example.loader is not None

shared_runtime = module_from_spec(example)

example.loader.exec_module(shared_runtime)
