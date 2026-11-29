"""Tool 1 - Find: locate a candidate model's paper, repo and notebook; biomodels.org pre-check.
NOT BUILT YET (only Stage is implemented)."""
NAME = "find"
DESCRIPTION = ("Find a model's paper DOI, code repository and Colab notebook, and check "
               "biomodels.org for an existing entry before any staging. (Not implemented yet.)")
INPUT_SCHEMA = {"type": "object", "properties": {"query": {"type": "string"}},
                "required": ["query"], "additionalProperties": False}
OUTPUT_SCHEMA = {"type": "object"}


def run(log=None, **kwargs):
    raise NotImplementedError("Tool 1 (find) is not built yet")
