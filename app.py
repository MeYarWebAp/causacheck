import sys
import importlib.util
from pathlib import Path


def _load_pipeline_module():
    for candidate in ("pipeline.py", "pipeline-v13.py", "pipeline-v13-clean.py"):
        p = Path(__file__).with_name(candidate)
        if p.exists():
            module_name = "causacheck_pipeline"
            spec = importlib.util.spec_from_file_location(module_name, p)
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                sys.modules[module_name] = mod
                spec.loader.exec_module(mod)
                return mod
    import pipeline as mod  # type: ignore[no-redef]
    return mod
