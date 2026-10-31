"""Test setup. Tests run offline and need no model, audio or dataset.

If faster_whisper is not installed, a minimal stand-in is registered so the
wrapper code can be imported and exercised with a fake model.
"""

import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import faster_whisper  # noqa: F401
except ImportError:
    stub = types.ModuleType("faster_whisper")

    class WhisperModel:  # replaced per test with monkeypatch
        def __init__(self, *args, **kwargs):
            pass

    stub.WhisperModel = WhisperModel
    sys.modules["faster_whisper"] = stub
