"""Orchestrator: one LLM, 4 tools, 3 human checkpoints.

    python -m agent.orchestrator "Curate GMWI2: doi 10.1038/... repo https://github.com/..."

The LLM chooses tool calls (OpenAI-style function calling via agent/llm.py). The
orchestrator, not the LLM, enforces the checkpoints: after `stage` -> checkpoint 1,
after `run_verify` -> checkpoint 2, before `package` -> checkpoint 3. A no-go (or
no answer) ends the run.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from . import checkpoints
from .llm import LLM
from .runlog import RunLog
from .tools import call as call_tool, openai_specs

SYSTEM_PROMPT = (Path(__file__).resolve().parent.parent / "prompts" / "system.md").read_text()
MAX_STEPS = 20


def _checkpoint_after(name: str, result: dict, log) -> str | None:
    if name == "stage":
        return checkpoints.ask(1, "gate report", checkpoints.gate_report(result), log)
    if name == "run_verify":
        return checkpoints.ask(2, "reproduction result", json.dumps(result, indent=2), log)
    return None


def run(task: str) -> int:
    llm = LLM()
    log = RunLog(model=llm.model, base_url=llm.base_url, tag="orchestrator")
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": task}]
    log.event("user_task", task=task)
    try:
        for _ in range(MAX_STEPS):
            reply = llm.chat(messages, tools=openai_specs())
            log.llm_call(llm.model, reply.usage, reply.retries)
            messages.append(reply.message)
            calls = reply.message.get("tool_calls") or []
            if not calls:
                print(reply.message.get("content") or "")
                log.close(status="finished")
                return 0
            for tc in calls:
                name = tc["function"]["name"]
                args = json.loads(tc["function"]["arguments"] or "{}")
                log.event("tool_call", tool=name, args=args, call_id=tc["id"])
                if name == "package":
                    d = checkpoints.ask(3, "approve packaging", json.dumps(args, indent=2), log)
                    if d != "go":
                        log.close(status=f"stopped at checkpoint 3 ({d})")
                        return 2
                try:
                    result = call_tool(name, args, log)
                except Exception as e:  # tool errors go back to the model, not swallowed
                    result = {"error": f"{type(e).__name__}: {e}"}
                log.event("tool_result", tool=name, call_id=tc["id"], result=result)
                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(result)})
                if "error" not in result:
                    d = _checkpoint_after(name, result, log)
                    if d is not None and d != "go":
                        n = 1 if name == "stage" else 2
                        log.close(status=f"stopped at checkpoint {n} ({d})")
                        return 2
        log.close(status="max steps reached")
        return 1
    except Exception as e:
        log.close(status="error", error=f"{type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python -m agent.orchestrator '<task>'")
    sys.exit(run(" ".join(sys.argv[1:])))
