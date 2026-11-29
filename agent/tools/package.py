"""Tool 4 - Package: assemble the BioModels submission folder in the M007_GMWI2 layout
(README findings, metadata.yaml -> .ttl/.json). NOT BUILT YET."""
NAME = "package"
DESCRIPTION = ("Assemble the per-model package (README, metadata, Dockerfiles, examples) in the "
               "M007_GMWI2 layout. (Not implemented yet.)")
INPUT_SCHEMA = {"type": "object", "properties": {"model_id": {"type": "string"}},
                "required": ["model_id"], "additionalProperties": False}
OUTPUT_SCHEMA = {"type": "object"}


def run(log=None, **kwargs):
    raise NotImplementedError("Tool 4 (package) is not built yet")
