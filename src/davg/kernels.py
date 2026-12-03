"""Load the checksum-verified 07C implementation without relative imports.

English diagnostic messages are the only edits to the archived numerical kernel.
The public package owns orchestration, dataset validation and experiment outputs.
"""
import importlib.util
import sys
from pathlib import Path
from .io import sha
from .reference.native_attention import install_07c2_native_attention

REFERENCE_SHA = '19023e9c9134f49e90aafb52d9c07fa8f4ca43960efe64606899d8c9feca4657'


def load():
    name = 'davg_reference_07c'
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).with_name('reference')/'pipeline_07c.py'
    if sha(path) != REFERENCE_SHA:
        raise RuntimeError('Reference kernel changed; use a new protocol/version')
    spec = importlib.util.spec_from_file_location(name,path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
        install_07c2_native_attention(mod)
    except Exception:
        sys.modules.pop(name,None)
        raise
    return mod
