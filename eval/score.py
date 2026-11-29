"""Score Stage output against the answer key (the team's curation tracker), field by field.

    python eval/score.py --ids M003 M009 M013            # reads eval/runs/<ID>.json
    python eval/score.py --ids M003 --csv eval/score.csv

Each field is scored as match / MISMATCH / SAME-FILE-DIFF-RELEASE / n/a.
SAME-FILE-DIFF-RELEASE: the agent picked the same file (name with dates/versions removed) from the
same repo but a different GitHub release than the key. It is NOT a match: it counts against accuracy
like a mismatch, and is reported in its own column. n/a means the key says Unclear/Partial/TBD
or is blank, so there is nothing to score against. Accuracy counts only the scorable fields.

Field -> answer-key column
  weights.pass     Trained Weights Available?          Yes/No
  weights.link     Model / Weights Link                agent's file/URL found in the key link (or vice versa)
  data.pass        Model Input Features Available?     Yes/No  (the hard blocker per the tracker's READ ME)
  data.link        Dataset Link
  licence.spdx     Licence                             normalised SPDX ("BSD" matches any BSD-*)
  licence.pass     Licence OK for BioModels?           Yes/No
  published.pass   Publication Status                  journal/conference = peer-reviewed -> True;
                                                       preprint / repo only -> False
  published.doi    DOI / PubMed ID                     DOI contained in the key cell
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import urllib.parse
from pathlib import Path

HERE = Path(__file__).resolve().parent
YES, NO = {"yes"}, {"no"}
PEER_REVIEWED = {"peer-reviewed (journal)", "conference paper"}
NOT_PUBLISHED = {"preprint", "no publication (repo only)", "not published"}
NA_LINK = re.compile(r"^(same repo|n/?a|tbd|-|none|public|sample accessions)", re.I)


def load_key(path: Path) -> dict[str, dict]:
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    # First data row is the sheet's worked example (Sammut2022, re-uses M001): skip it.
    rows = rows[1:]
    key = {}
    for r in rows:
        mid = (r.get("Model ID") or "").strip()
        if mid and mid not in key:
            key[mid] = r
    return key


def _yn(cell: str):
    c = (cell or "").strip().lower()
    return True if c in YES else False if c in NO else None


def _norm_url(u: str) -> str:
    u = urllib.parse.unquote((u or "").strip().lower())
    u = re.sub(r"^https?://(www\.)?", "", u).rstrip("/")
    # pinned blob/raw URLs -> repo-relative path
    u = re.sub(r"^raw\.githubusercontent\.com/([^/]+/[^/]+)/[^/]+/", r"github.com/\1/blob/X/", u)
    u = re.sub(r"/(blob|tree|raw)/(refs/heads/)?[^/]+/", "/blob/X/", u)
    return u


REL_RE = re.compile(r"github\.com/([^/]+/[^/]+)/releases/(?:download|tag)/([^/?#]+)(?:/([^?#]+))?", re.I)
DIFF_RELEASE = "diff_release"


def _release_parts(u: str):
    m = REL_RE.search(urllib.parse.unquote(u or ""))
    return (m.group(1).lower(), m.group(2), (m.group(3) or "").rsplit("/", 1)[-1] or None) if m else None


def _family(filename: str) -> str:
    """File identity without its release stamp: drop date stamps and version numbers."""
    f = filename.lower()
    f = re.sub(r"(?<!\d)\d{8}(?!\d)|(?<!\d)\d{6}(?!\d)", "", f)
    f = re.sub(r"v?\d+(\.\d+)+", "", f)
    return re.sub(r"[._\-]{2,}", ".", f)


def _same_file_other_release(agent_links: list[dict], key_cell: str) -> bool:
    k = _release_parts(key_cell.split()[0])
    if not k or not k[2] or not agent_links:
        return False  # key must name a release asset (not just a release page)
    a = _release_parts(agent_links[0].get("url") or "")
    return bool(a and a[2] and a[0] == k[0] and a[1] != k[1] and _family(a[2]) == _family(k[2]))


def _link_match(agent_gate: dict, agent_links: list[dict], key_cell: str):
    cell = (key_cell or "").strip()
    if not cell or NA_LINK.match(cell):
        return None, "key has no specific link"
    if not agent_gate.get("pass") or not agent_gate.get("value"):
        return False, None  # agent found nothing; its fallback repo URL must not count as a hit
    k = _norm_url(cell.split()[0])
    cands = [agent_gate.get("value"), agent_gate.get("evidence_url")]
    cands += [c.get("url") for c in agent_links[:1]] + [c.get("evidence_url") for c in agent_links[:1]]
    for c in filter(None, cands):
        a = _norm_url(c)
        if a and (a in k or k in a or (("/" in a) and k.endswith(a.split("/blob/x/")[-1]))):
            return True, c
        tail = a.split("/blob/x/")[-1]
        if tail and len(tail) > 3 and tail in k:
            return True, c
    if _same_file_other_release(agent_links, cell):
        return DIFF_RELEASE, (agent_links[0].get("source") or "") + ": " + str(agent_gate.get("value"))
    return False, agent_gate.get("value")


def _spdx_match(agent_spdx, agent_pass, key_cell):
    c = (key_cell or "").strip()
    if not c or c.lower() in {"unclear", "tbd"}:
        return None
    if c.lower() == "no licence stated":
        return agent_spdx is None and not agent_pass
    if agent_spdx is None:
        return False
    a, k = agent_spdx.lower(), c.lower()
    if k == "bsd":
        return a.startswith("bsd-")
    return a == k


def score_one(mid: str, out: dict, row: dict) -> list[dict]:
    g = out["gates"]
    res = []

    def add(field, agent, key, verdict, conf=None):
        label = {True: "match", False: "MISMATCH", None: "n/a", DIFF_RELEASE: "SAME-FILE-DIFF-RELEASE"}[verdict]
        res.append({"model": mid, "field": field, "agent": agent, "key": key, "result": label, "confidence": conf})

    kw = _yn(row.get("Trained Weights Available?"))
    add("weights.pass", g["weights"]["pass"], row.get("Trained Weights Available?"),
        None if kw is None else g["weights"]["pass"] == kw, g["weights"]["confidence"])
    m, val = _link_match(g["weights"], out["links"].get("weights", []), row.get("Model / Weights Link"))
    add("weights.link", val, row.get("Model / Weights Link"), m, g["weights"]["confidence"])

    kd = _yn(row.get("Model Input Features Available?"))
    add("data.pass", g["data"]["pass"], row.get("Model Input Features Available?"),
        None if kd is None else g["data"]["pass"] == kd, g["data"]["confidence"])
    m, val = _link_match(g["data"], out["links"].get("data", []), row.get("Dataset Link"))
    add("data.link", val, row.get("Dataset Link"), m, g["data"]["confidence"])

    add("licence.spdx", out["licence_spdx"], row.get("Licence"),
        _spdx_match(out["licence_spdx"], g["licence"]["pass"], row.get("Licence")), g["licence"]["confidence"])
    kl = _yn(row.get("Licence OK for BioModels?"))
    add("licence.pass", g["licence"]["pass"], row.get("Licence OK for BioModels?"),
        None if kl is None else g["licence"]["pass"] == kl, g["licence"]["confidence"])

    ps = (row.get("Publication Status") or "").strip().lower()
    kp = True if ps in PEER_REVIEWED else False if ps in NOT_PUBLISHED else None
    add("published.pass", g["published"]["pass"], row.get("Publication Status"),
        None if kp is None else g["published"]["pass"] == kp, g["published"]["confidence"])
    doi = (out.get("paper") or {}).get("doi")
    kcell = row.get("DOI / PubMed ID") or ""
    add("published.doi", doi, kcell, None if not kcell.strip() else bool(doi) and doi.lower() in kcell.lower())
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key", default=str(HERE / "answer_key.csv"))
    ap.add_argument("--runs", default=str(HERE / "runs"), help="folder of <ID>.json Stage outputs")
    ap.add_argument("--ids", nargs="+", required=True)
    ap.add_argument("--csv", help="also write the per-field table here")
    a = ap.parse_args(argv)

    key = load_key(Path(a.key))
    rows = []
    for mid in a.ids:
        if mid not in key:
            print(f"{mid}: not in answer key", file=sys.stderr)
            return 1
        out = json.loads((Path(a.runs) / f"{mid}.json").read_text())
        rows += score_one(mid, out, key[mid])

    def cut(x, n=46):
        s = "" if x is None else str(x)
        return s if len(s) <= n else s[: n - 1] + "…"

    print(f"| model | field | agent | answer key | conf | result |\n|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['model']} | {r['field']} | {cut(r['agent'])} | {cut(r['key'])} | {r['confidence'] or ''} | {r['result']} |")

    print("\n| model | match | mismatch | same file, diff release | n/a | accuracy (exact, scorable) |"
          "\n|---|---|---|---|---|---|")
    for mid in a.ids + ["ALL"]:
        sel = [r for r in rows if mid == "ALL" or r["model"] == mid]
        m = sum(r["result"] == "match" for r in sel)
        x = sum(r["result"] == "MISMATCH" for r in sel)
        dr = sum(r["result"] == "SAME-FILE-DIFF-RELEASE" for r in sel)
        n = sum(r["result"] == "n/a" for r in sel)
        tot = m + x + dr  # a different release is scorable and is not a match
        acc = f"{m}/{tot} = {m / tot:.0%}" if tot else "-"
        print(f"| {mid} | {m} | {x} | {dr} | {n} | {acc} |")

    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
