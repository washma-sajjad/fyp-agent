"""The 3 human checkpoints. Each prints a report, asks go/no-go and logs the answer.

  1. after Stage       - gate report (weights, data, licence, published)
  2. after Run&Verify  - reproduction status and findings
  3. before Package    - final package/metadata, before anything is written for submission

With no terminal attached the answer is recorded as "pending": nobody approved it,
so the pipeline must stop.
"""
from __future__ import annotations

import sys

GATES = ("weights", "data", "licence", "published")


def ask(n: int, title: str, report: str, log) -> str:
    print(f"\n=== CHECKPOINT {n}: {title} ===\n{report}")
    if not sys.stdin.isatty():
        decision = "pending"
        print("\n(no terminal attached: decision recorded as PENDING, pipeline stops)")
    else:
        while True:
            a = input("\nGo or no-go? [go/no-go]: ").strip().lower()
            if a in ("go", "no-go", "nogo", "no"):
                decision = "go" if a == "go" else "no-go"
                break
        note = input("Note for the log (optional): ").strip()
        log.event("checkpoint", n=n, title=title, decision=decision, note=note)
        return decision
    log.event("checkpoint", n=n, title=title, decision=decision)
    return decision


def gate_report(stage_out: dict) -> str:
    rows = [f"{'gate':<10}{'pass':<6}{'conf':<8}value / evidence"]
    for g in GATES:
        r = stage_out["gates"][g]
        rows.append(f"{g:<10}{('YES' if r['pass'] else 'NO'):<6}{r['confidence']:<8}{r['value']}")
        rows.append(f"{'':<24}{r['evidence_url']}")
        if r.get("reason"):
            rows.append(f"{'':<24}why: {r['reason']}")
    rows.append(f"\nlicence SPDX: {stage_out['licence_spdx']}")
    rows.append(f"repo pinned at commit: {stage_out['repo']['commit']}")
    rows.append("downloads (staged, not executed):")
    for d in stage_out["downloads"]:
        state = f"sha256 {d['sha256']}" if d["ok"] else f"FAILED: {d.get('error')}"
        rows.append(f"  - {d['role']}: {d['url']}\n      {d['bytes']} bytes, {state}")
    if stage_out.get("notes"):
        rows.append("notes:")
        rows += [f"  - {x}" for x in stage_out["notes"]]
    return "\n".join(rows)
