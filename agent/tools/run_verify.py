"""Tool 3 - Run & Verify: build/run Dockerfile.train and Dockerfile.predict, diff outputs and
metrics against expected values. NOT BUILT YET."""
NAME = "run_verify"
DESCRIPTION = ("Build and run a model package's Docker images and compare outputs/metrics "
               "with the expected values. Never patches code to match the paper. (Not implemented yet.)")
INPUT_SCHEMA = {"type": "object", "properties": {"package_dir": {"type": "string"}},
                "required": ["package_dir"], "additionalProperties": False}
OUTPUT_SCHEMA = {"type": "object"}


def run(log=None, **kwargs):
    raise NotImplementedError("Tool 3 (run_verify) is not built yet")
