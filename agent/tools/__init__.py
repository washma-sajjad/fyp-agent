"""Tool registry. Each tool module exposes NAME, DESCRIPTION, INPUT_SCHEMA, OUTPUT_SCHEMA, run().
Modules are imported lazily so `python -m agent.tools.<tool>` runs cleanly."""
import importlib

import jsonschema

TOOL_NAMES = ("find", "stage", "run_verify", "package")


def _mod(name: str):
    return importlib.import_module(f"{__name__}.{name}")


def openai_specs() -> list[dict]:
    """Tool list in OpenAI function-calling format."""
    return [{"type": "function",
             "function": {"name": m.NAME, "description": m.DESCRIPTION, "parameters": m.INPUT_SCHEMA}}
            for m in map(_mod, TOOL_NAMES)]


def call(name: str, args: dict, log) -> dict:
    if name not in TOOL_NAMES:
        raise KeyError(f"unknown tool {name!r}")
    mod = _mod(name)
    jsonschema.validate(args, mod.INPUT_SCHEMA)
    out = mod.run(log=log, **args)
    jsonschema.validate(out, mod.OUTPUT_SCHEMA)
    return out
