"""Tool 2 - Stage: decide the 4 gates for one model and stage its artefacts.

Input : paper DOI/URL + code repository URL (GitHub).
Output: per gate (weights, data, licence, published) -> pass/value/evidence_url/confidence,
        the licence SPDX id, download links, and the staged downloads with sha256.

Deterministic: GitHub REST API + Crossref only, no LLM. Everything it fetches is
logged. Downloads are stored as inert, read-only bytes under staging/. They are never
executed, imported, unpickled or unzipped.

CLI (prints the gate report and asks checkpoint 1):
    python -m agent.tools.stage --paper 10.1038/s41467-024-51651-9 \
        --repo https://github.com/danielchang2002/GMWI2
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.parse
from pathlib import Path, PurePosixPath

from ..net import HTTPError, download as fetch_file, get_json, get_text
from ..runlog import ROOT, NullLog, RunLog

NAME = "stage"
DESCRIPTION = ("Check the 4 gates (weights, data, licence, published) for a model from its paper "
               "DOI/URL and code repository URL, and download the authors' weights/data/licence to a "
               "staging folder with sha256 (never executed). Returns the gate report.")

_GATE = {
    "type": "object",
    "properties": {
        "pass": {"type": "boolean"},
        "value": {"type": ["string", "null"]},
        "evidence_url": {"type": ["string", "null"]},
        "confidence": {"enum": ["high", "medium", "low"]},
    },
    "required": ["pass", "value", "evidence_url", "confidence"],
}
INPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "paper": {"type": "string", "description": "Paper DOI (10.xxxx/...) or a URL containing it"},
        "repo": {"type": "string", "description": "Code repository URL, e.g. https://github.com/owner/name"},
        "download": {"type": "boolean", "default": True},
        "max_download_mb": {"type": "number", "default": 200},
    },
    "required": ["paper", "repo"],
    "additionalProperties": False,
}
OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "gates": {"type": "object",
                  "properties": {g: _GATE for g in ("weights", "data", "licence", "published")},
                  "required": ["weights", "data", "licence", "published"]},
        "licence_spdx": {"type": ["string", "null"]},
        "links": {"type": "object"},
        "downloads": {"type": "array", "items": {
            "type": "object",
            "properties": {"role": {"type": "string"}, "url": {"type": "string"},
                           "path": {"type": ["string", "null"]}, "sha256": {"type": ["string", "null"]},
                           "bytes": {"type": "integer"}, "ok": {"type": "boolean"}},
            "required": ["role", "url", "path", "sha256", "bytes", "ok"]}},
        "paper": {"type": "object"},
        "repo": {"type": "object"},
        "staging_dir": {"type": ["string", "null"]},
        "notes": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["gates", "licence_spdx", "links", "downloads", "paper", "repo", "staging_dir", "notes"],
}

STAGING = ROOT / "staging"

WEIGHT_EXT = {".joblib", ".pkl", ".pickle", ".pt", ".pth", ".h5", ".hdf5", ".keras", ".onnx",
              ".ckpt", ".safetensors", ".pb", ".sav", ".tflite", ".mlmodel", ".rds", ".bin", ".model"}
DATA_EXT = {".csv", ".tsv", ".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".h5ad", ".parquet",
            ".feather", ".xlsx", ".xls", ".fasta", ".fa", ".fna", ".faa", ".fastq", ".fq", ".npz",
            ".npy", ".mat", ".rdata", ".biom", ".vcf", ".bed", ".mtx", ".loom", ".arff"}
ARCHIVE_OR_TABLE = {".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".csv", ".tsv", ".parquet",
                    ".h5ad", ".xlsx", ".feather"}
NEG_PATH = re.compile(r"(^|[/_\-.])(raw|old|archive|deprecated|backup|legacy|tmp|temp|tutorial|"
                      r"example|examples|demo|toy|tiny|test|tests|figure|figures|docs?)([/_\-.]|$)", re.I)
NEG_DATA = re.compile(r"(^|[/_\-.])(results?|outputs?|predictions?)([/_\-.]|$)", re.I)
WEIGHT_WORD = re.compile(r"model|weight|checkpoint|ckpt|pretrained|trained|best|final", re.I)
WEIGHT_DIR = {"models", "model", "weights", "checkpoints", "pretrained", "src", "lib"}
DATA_WORD = re.compile(r"data|dataset|train|cohort|samples|matrix|features|counts|abundance|profiles?", re.I)
DATA_DIR = {"data", "dataset", "datasets", "manuscript", "input", "inputs"}
URL_RE = re.compile(r"https?://[^\s)\]>\"'`]+")
HOSTS_WEIGHTS = ("zenodo.org", "figshare.com", "huggingface.co", "drive.google.com", "dropbox.com",
                 "osf.io", "doi.org/10.5281")
HOSTS_DATA = HOSTS_WEIGHTS + ("ncbi.nlm.nih.gov/geo", "ncbi.nlm.nih.gov/sra", "ebi.ac.uk/ena",
                              "ebi.ac.uk/biostudies", "kaggle.com", "datadryad.org", "mendeley.com",
                              "physionet.org", "synapse.org", "cbioportal.org", "portal.gdc.cancer.gov")
ACCESSION_RE = re.compile(r"\b(GSE\d{3,}|PRJNA\d+|PRJEB\d+|SRP\d+|ERP\d+|E-MTAB-\d+|EGAS\d+)\b")
DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"<>]+", re.I)


# ----------------------------------------------------------------------------- helpers
COMPRESSION = {".gz", ".bz2", ".xz", ".zst", ".lz4"}


PART_RE = re.compile(r"\.part\.?[a-z0-9]{1,3}$", re.I)


def _ext(path: str) -> str:
    """Outer suffix (".gz" for "x.onnx.gz"; ".bz2" for the split archive "x.tar.bz2.part.aa")."""
    return PurePosixPath(PART_RE.sub("", path.lower())).suffix


def _inner_ext(path: str) -> str:
    """Suffix under a compression layer: ".onnx" for "x.onnx.gz"; else the outer suffix."""
    s = PurePosixPath(PART_RE.sub("", path.lower())).suffixes
    if len(s) >= 2 and s[-1] in COMPRESSION:
        return s[-2]
    return s[-1] if s else ""


def _is_weight_file(path: str) -> bool:
    return _ext(path) in WEIGHT_EXT or _inner_ext(path) in WEIGHT_EXT


SIDECAR_EXT = {".sha256", ".sha512", ".md5", ".sig", ".asc", ".pdf", ".txt", ".md", ".png", ".jpg",
               ".svg", ".html", ".log", ".whl"}
BUNDLE_EXT = {".zip", ".tar", ".tgz", ".gz", ".bz2", ".xz", ".7z", ".zst"}


def _is_sidecar(name: str) -> bool:
    """Checksums, signatures, reports, wheels: never the weights or the data themselves."""
    return _ext(name) in SIDECAR_EXT


def _is_release_weight(name: str) -> bool:
    """A release asset is a weight if it has a weight extension, or is an archive named like weights."""
    if _is_sidecar(name):
        return False
    if _is_weight_file(name):
        return True
    return _ext(name) in BUNDLE_EXT and bool(re.search(r"model|weight|checkpoint|pretrained", name, re.I))


def _tokens(repo_name: str) -> set[str]:
    toks = {t for t in re.split(r"[-_.\s]+", repo_name.lower()) if len(t) >= 3}
    toks.add(re.sub(r"[^a-z0-9]", "", repo_name.lower()))
    return {t for t in toks if t}


def _parse_repo(url: str) -> tuple[str, str]:
    m = re.match(r"(?:https?://)?(?:www\.)?github\.com/([^/\s]+)/([^/\s#?]+)", url.strip())
    if not m:
        raise ValueError(f"only GitHub repositories are supported so far: {url!r}")
    return m.group(1), m.group(2).removesuffix(".git")


def _parse_doi(paper: str) -> str | None:
    m = DOI_RE.search(urllib.parse.unquote(paper))
    return m.group(0).rstrip(".,;)") if m else None


def _score_weight(path: str, toks: set[str]) -> int:
    p = PurePosixPath(path)
    name, dirs = p.name.lower(), [d.lower() for d in p.parts[:-1]]
    s = 1
    if any(t in name for t in toks):
        s += 3
    if WEIGHT_WORD.search(name):
        s += 1
    if set(dirs) & WEIGHT_DIR or any(d in toks for d in dirs):
        s += 2
    if NEG_PATH.search(path):
        s -= 2
    if _inner_ext(path) in {".bin", ".model"}:
        s -= 1  # ambiguous extensions
    return s


def _score_data(path: str, size: int | None) -> int:
    p = PurePosixPath(path)
    name, dirs = p.name.lower(), [d.lower() for d in p.parts[:-1]]
    s = 0
    if DATA_WORD.search(name):
        s += 2
    if set(dirs) & DATA_DIR:
        s += 2
    if _ext(path) in ARCHIVE_OR_TABLE:
        s += 1
    if size is not None:
        s += 1 if size > 1_000_000 else (-1 if size < 10_000 else 0)
    if NEG_PATH.search(path):
        s -= 3
    if NEG_DATA.search(path):
        s -= 2
    return s


# Files under test/example folders are fixtures, never the training data.
FIXTURE_DIR = re.compile(r"(^|/)(tests?|testing|examples?|fixtures?|demo|toy)/", re.I)
MIN_DATA_BYTES = 1024  # a training set is never smaller than this; smaller files are fixtures


def _all_releases(api: str, log, notes: list[str], max_pages: int = 10) -> list[dict]:
    """Every release (paginated, 100 per page). Old releases often carry the paper's weights."""
    out = []
    for page in range(1, max_pages + 1):
        try:
            batch = get_json(f"{api}/releases?per_page=100&page={page}", log)
        except HTTPError:
            break
        out += batch
        if len(batch) < 100:
            return out
    notes.append(f"stopped listing releases after {max_pages} pages")
    return out


HEAD = "9999-12-31"  # repo files are read at the pinned HEAD commit: newer than any release
_CONF_ORDER = ["low", "medium", "high"]


def _rank(c: dict) -> tuple:
    """Plain ordering: best score first, then newest. Release choice is done by _choose()."""
    return (c["score"], c.get("released") or HEAD)


def _cap(conf: str, at_most: str) -> str:
    return _CONF_ORDER[min(_CONF_ORDER.index(conf), _CONF_ORDER.index(at_most))]


def _tag_in_text(tag: str, text: str) -> bool:
    """Is a release tag literally named in the paper text? Tags without a digit ("latest") never count."""
    if not text or len(tag) < 2 or not re.search(r"\d", tag):
        return False
    pat = r"(?<![\w.\-])v?" + re.escape(tag.lstrip("vV")) + r"(?![\w\-]|\.\d)"
    return re.search(pat, text, re.I) is not None


def _choose(kind: str, cands: list[dict], hi_min: int, paper: dict, statement: dict) -> tuple:
    """Pick the candidate to use. Returns (cands with the chosen one first, confidence, reason, notes).

    Release rule (team decision 2026-11-29):
      1. a release whose tag is named in the paper's code/data availability text, else
      2. the last release published on or before the paper's publication date, else
      3. the newest release, with confidence LOW and the reason stated.
    Repo files at the pinned commit are used when they score at least as well as any release asset.
    """
    cands = sorted(cands, key=_rank, reverse=True)
    rel = [c for c in cands if c.get("released")]
    repo = [c for c in cands if not c.get("released")]
    if not rel or (repo and repo[0]["score"] >= rel[0]["score"]):
        return cands, _confidence(cands, hi_min), None, []

    releases = {}  # tag -> date, for releases that hold at least one candidate
    for c in rel:
        releases.setdefault(c["source"], c["released"])
    newest_first = sorted(releases.items(), key=lambda kv: kv[1], reverse=True)
    others = lambda chosen: ", ".join(f"{t} ({d})" for t, d in newest_first if t != chosen)

    named = [t for t, _ in newest_first if _tag_in_text(t.removeprefix("release "), statement.get("text", ""))]
    pdate = paper.get("date")
    if named:
        tag, rule = named[0], f"named in the paper's {statement.get('scope', 'text')}"
        if len(named) > 1:
            rule += f" (also named: {', '.join(named[1:])})"
        cap = "high"
    elif pdate and (before := [(t, d) for t, d in newest_first if d <= pdate]):
        tag, rule, cap = before[0][0], f"last release on or before the publication date ({pdate})", "medium"
    else:
        tag, cap = newest_first[0][0], "low"
        why = ("no publication date" if not pdate else f"every candidate release is after publication ({pdate})")
        stmt = statement.get("status", "paper text not checked")
        rule = f"FALLBACK to the newest release: no paper-era release identified ({why}; {stmt})"

    in_tag = [c for c in rel if c["source"] == tag]
    top = in_tag[0]
    rest = [c for c in cands if c is not top]
    conf = _cap(_confidence(in_tag, hi_min), cap)
    reason = f"{kind} from {tag} ({releases[tag]}): {rule}"
    notes = [reason]
    if len(releases) > 1:
        notes.append(f"other candidate releases for {kind}, newest first: {others(tag)}")
    if PART_RE.search(top["path"]):
        parts = [c["path"] for c in in_tag if PART_RE.sub("", c["path"]) == PART_RE.sub("", top["path"])]
        notes.append(f"{top['path']} is one part of a split archive ({len(parts)} parts in {tag}); "
                     "only the first part is staged")
    return [top] + rest, conf, reason, notes


def _paper_statement(doi: str | None, log, notes: list[str]) -> dict:
    """Open-access full text from Europe PMC; prefer its code/data availability sections."""
    if not doi:
        return {"status": "no DOI"}
    try:
        q = urllib.parse.quote(f'DOI:"{doi}"')
        res = get_json(f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?query={q}"
                       "&format=json&resultType=lite", log, timeout=20)["resultList"]["result"]
        pmcid = next((r["pmcid"] for r in res if r.get("pmcid") and r.get("isOpenAccess") == "Y"), None)
        if not pmcid:
            return {"status": "no open-access full text in Europe PMC"}
        xml = get_text(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML", log, timeout=30)
    except (HTTPError, KeyError, ValueError, TimeoutError, OSError) as e:
        notes.append(f"paper full text could not be fetched from Europe PMC: {e}")
        return {"status": "Europe PMC lookup failed"}
    secs = re.findall(r"<sec\b[^>]*>\s*<title>([^<]*availab[^<]*)</title>(.*?)</sec>", xml, re.I | re.S)
    notes_xml = re.findall(r'<notes\b[^>]*notes-type="[^"]*availab[^"]*"[^>]*>(.*?)</notes>', xml, re.I | re.S)
    secs += [("availability notes", x) for x in notes_xml]
    strip = lambda x: re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", x))
    if secs:
        return {"status": f"checked availability sections of {pmcid}", "scope": "availability statement",
                "text": " ".join(strip(t) + " " + strip(b) for t, b in secs)}
    return {"status": f"{pmcid} has no availability section; searched the whole text", "scope": "full text",
            "text": strip(xml)}


def _confidence(cands: list[dict], hi_min: int) -> str:
    if not cands:
        return "medium"
    top = cands[0]["score"]
    second = cands[1]["score"] if len(cands) > 1 else -99
    if top >= hi_min and top - second >= 2:
        return "high"
    return "medium" if top >= 2 else "low"


def _readme_links(readme: str) -> list[tuple[str, str]]:
    """(url, the line it appears on) for every link in the README."""
    out = []
    for line in readme.splitlines():
        for u in URL_RE.findall(line):
            out.append((u.rstrip(".,;:"), line.strip()))
    return out


def _period_end(dp: list) -> str:
    """Crossref date-parts -> ISO date; a month/year-only date means its last day."""
    import calendar
    y = int(dp[0]); m = int(dp[1]) if len(dp) > 1 and dp[1] else 12
    d = int(dp[2]) if len(dp) > 2 and dp[2] else calendar.monthrange(y, m)[1]
    return f"{y:04d}-{m:02d}-{d:02d}"


# ----------------------------------------------------------------------------- gates
def _published_gate(doi: str | None, paper_in: str, log, notes: list[str]) -> tuple[dict, dict]:
    if not doi:
        notes.append(f"no DOI found in {paper_in!r}; publication could not be checked")
        return ({"pass": False, "value": None, "evidence_url": paper_in or None, "confidence": "low"},
                {"doi": None})
    try:
        msg = get_json(f"https://api.crossref.org/works/{urllib.parse.quote(doi)}", log)["message"]
    except HTTPError as e:
        notes.append(f"Crossref lookup failed for {doi}: {e}")
        return ({"pass": False, "value": None, "evidence_url": f"https://doi.org/{doi}", "confidence": "low"},
                {"doi": doi})
    ctype = msg.get("type")
    journal = (msg.get("short-container-title") or msg.get("container-title") or [None])[0]
    full_journal = (msg.get("container-title") or [None])[0]
    parts = (msg.get("published") or msg.get("issued") or {}).get("date-parts") or [[None]]
    year = parts[0][0]
    dates = [(msg.get(k) or {}).get("date-parts", [[None]])[0] for k in ("published-online", "published-print", "issued")]
    dates = [_period_end(dp) for dp in dates if dp and dp[0]]
    pdate = min(dates) if dates else None
    info = {"doi": doi, "type": ctype, "journal": full_journal, "journal_short": journal, "year": year,
            "date": pdate,
            "title": (msg.get("title") or [None])[0], "publisher": msg.get("publisher")}
    if ctype == "journal-article":
        gate = {"pass": True, "value": f"{journal} {year}", "evidence_url": f"https://doi.org/{doi}",
                "confidence": "high"}
    else:
        later = [r.get("id") for r in (msg.get("relation") or {}).get("is-preprint-of", [])]
        if later:
            notes.append(f"{doi} is a {ctype}; Crossref links a published version: {', '.join(later)}"
                         " - re-run Stage with that DOI")
        gate = {"pass": False, "value": f"{ctype} ({msg.get('publisher')}, {year})",
                "evidence_url": f"https://doi.org/{doi}", "confidence": "high"}
    return gate, info


# Distinctive clauses of common licences. All phrases of an entry must appear (whitespace/case-insensitive).
# Order matters: more specific entries first.
LICENCE_TEXTS = [
    ("Apache-2.0", ["apache license", "version 2.0"]),
    ("LGPL-3.0", ["gnu lesser general public license", "version 3"]),
    ("GPL-3.0", ["gnu general public license", "version 3"]),
    ("GPL-2.0", ["gnu general public license", "version 2"]),
    ("MPL-2.0", ["mozilla public license", "2.0"]),
    ("CC0-1.0", ["cc0 1.0"]),
    ("BSD-3-Clause", ["redistribution and use in source and binary forms", "neither the name"]),
    ("BSD-2-Clause", ["redistribution and use in source and binary forms"]),
    ("MIT", ["permission is hereby granted, free of charge", "the software is provided \"as is\""]),
    ("ISC", ["permission to use, copy, modify, and/or distribute this software"]),
]


def _licence_from_text(text: str) -> str | None:
    t = re.sub(r"\s+", " ", text.lower())
    for spdx, phrases in LICENCE_TEXTS:
        if all(p in t for p in phrases):
            return spdx
    return None


def _licence_gate(owner, name, sha, log, notes) -> tuple[dict, str | None, str | None]:
    try:
        lic = get_json(f"https://api.github.com/repos/{owner}/{name}/license", log)
    except HTTPError as e:
        if e.status == 404:
            notes.append("GitHub finds no licence file in the repository")
            return ({"pass": False, "value": "no licence file", "confidence": "high",
                     "evidence_url": f"https://github.com/{owner}/{name}"}, None, None)
        raise
    spdx = (lic.get("license") or {}).get("spdx_id")
    path = lic.get("path")
    ev = f"https://github.com/{owner}/{name}/blob/{sha}/{path}"
    if not spdx or spdx == "NOASSERTION":
        try:
            text = get_text(f"https://raw.githubusercontent.com/{owner}/{name}/{sha}/{urllib.parse.quote(path)}", log)
        except HTTPError:
            text = ""
        guess = _licence_from_text(text)
        if guess:
            notes.append(f"GitHub could not identify {path}; its text matches the standard {guess} wording "
                         "(text match, not an official detection; check by hand)")
            return ({"pass": True, "value": guess, "evidence_url": ev, "confidence": "medium"}, guess, path)
        notes.append(f"licence file {path} exists but neither GitHub nor a text match identifies it; read it by hand")
        return ({"pass": False, "value": f"unrecognised licence ({path})", "evidence_url": ev,
                 "confidence": "low"}, None, path)
    return ({"pass": True, "value": spdx, "evidence_url": ev, "confidence": "high"}, spdx, path)


# ----------------------------------------------------------------------------- main
def run(paper: str, repo: str, download: bool = True, max_download_mb: float = 200, log=None) -> dict:
    log = log or NullLog()
    notes: list[str] = []
    owner, name = _parse_repo(repo)
    api = f"https://api.github.com/repos/{owner}/{name}"

    meta = get_json(api, log)
    branch = meta["default_branch"]
    sha = get_json(f"{api}/commits/{urllib.parse.quote(branch)}", log)["sha"]
    tree = get_json(f"{api}/git/trees/{sha}?recursive=1", log)
    if tree.get("truncated"):
        notes.append("GitHub tree listing was truncated; some files were not considered")
    blobs = [e for e in tree["tree"] if e["type"] == "blob"]
    try:
        readme = get_text(f"{api}/readme", log, accept="application/vnd.github.raw")
    except HTTPError:
        readme = ""
        notes.append("repository has no README")
    releases = _all_releases(api, log, notes)
    if meta.get("archived"):
        notes.append("repository is archived (read-only)")

    blob_url = lambda p: f"https://github.com/{owner}/{name}/blob/{sha}/{urllib.parse.quote(p)}"
    raw_url = lambda p: f"https://raw.githubusercontent.com/{owner}/{name}/{sha}/{urllib.parse.quote(p)}"
    toks = _tokens(name)
    links_readme = _readme_links(readme)
    doi = _parse_doi(paper)
    pub_gate, paper_info = _published_gate(doi, paper, log, notes)
    statement = {"status": "not needed"}
    if any(_is_release_weight(a["name"]) or DATA_WORD.search(a["name"])
           for r in releases for a in r.get("assets", [])):
        statement = _paper_statement(doi, log, notes)

    # ---- weights
    w = [{"source": "repo", "path": e["path"], "bytes": e.get("size"), "score": _score_weight(e["path"], toks),
          "url": raw_url(e["path"]), "evidence_url": blob_url(e["path"])}
         for e in blobs if _is_weight_file(e["path"])]
    for rel in releases:
        for a in rel.get("assets", []):
            if _is_release_weight(a["name"]):
                w.append({"source": f"release {rel.get('tag_name')}", "path": a["name"], "bytes": a.get("size"),
                          "released": (rel.get("published_at") or "")[:10],
                          "score": _score_weight(a["name"], toks) + 1,
                          "url": a["browser_download_url"], "evidence_url": rel.get("html_url")})
    w, w_conf, w_reason, w_notes = _choose("weights", w, 5, paper_info, statement) if w else ([], None, None, [])
    w_links = [{"source": "readme link", "url": u, "context": ctx[:200]} for u, ctx in links_readme
               if any(h in u for h in HOSTS_WEIGHTS) and WEIGHT_WORD.search(ctx)]
    if w:
        top = w[0]
        weights_gate = {"pass": True, "value": top["path"], "evidence_url": top["evidence_url"],
                        "confidence": w_conf}
        if w_reason:
            weights_gate["reason"] = w_reason
        notes += w_notes
        if len(w) > 1:
            notes.append("other weight-like files: " + ", ".join(c["path"] for c in w[1:6]))
    elif w_links:
        weights_gate = {"pass": True, "value": w_links[0]["url"], "evidence_url": w_links[0]["url"],
                        "confidence": "medium"}
        notes.append("weights only found as an external link in the README; contents not verified")
    else:
        weights_gate = {"pass": False, "value": None, "evidence_url": f"https://github.com/{owner}/{name}",
                        "confidence": "medium" if readme else "low"}
        notes.append("no trained weights in the repo, its releases or README links; check the paper's "
                     "code/data availability statement")

    # ---- data
    d = [{"source": "repo", "path": e["path"], "bytes": e.get("size"),
          "score": _score_data(e["path"], e.get("size")), "url": raw_url(e["path"]),
          "evidence_url": blob_url(e["path"])}
         for e in blobs if _ext(e["path"]) in DATA_EXT and not _is_weight_file(e["path"])
         and (e.get("size") or 0) >= MIN_DATA_BYTES and not FIXTURE_DIR.search(e["path"])]
    for rel in releases:
        for a in rel.get("assets", []):
            if (DATA_WORD.search(a["name"]) and not _is_sidecar(a["name"])
                    and not _is_release_weight(a["name"]) and not re.search(r"model|weight", a["name"], re.I)):
                d.append({"source": f"release {rel.get('tag_name')}", "path": a["name"], "bytes": a.get("size"),
                          "released": (rel.get("published_at") or "")[:10],
                          "score": _score_data(a["name"], a.get("size")) + 1,
                          "url": a["browser_download_url"], "evidence_url": rel.get("html_url")})
    d = [c for c in d if c["score"] >= 2]
    d, d_conf, d_reason, d_notes = _choose("data", d, 4, paper_info, statement) if d else ([], None, None, [])
    d_links = [{"source": "readme link", "url": u, "context": ctx[:200]} for u, ctx in links_readme
               if any(h in u for h in HOSTS_DATA) and not WEIGHT_WORD.search(ctx)]
    accessions = sorted(set(ACCESSION_RE.findall(readme)))
    if d:
        top = d[0]
        data_gate = {"pass": True, "value": top["path"], "evidence_url": top["evidence_url"],
                     "confidence": d_conf}
        if d_reason:
            data_gate["reason"] = d_reason
        notes += d_notes
        if len(d) > 1:
            notes.append("other data-like files: " + ", ".join(c["path"] for c in d[1:6]))
    elif d_links or accessions:
        val = d_links[0]["url"] if d_links else accessions[0]
        data_gate = {"pass": True, "value": val, "evidence_url": d_links[0]["url"] if d_links else None,
                     "confidence": "medium"}
        notes.append("data only referenced externally (README link/accession); availability not verified")
    else:
        data_gate = {"pass": False, "value": None, "evidence_url": f"https://github.com/{owner}/{name}",
                     "confidence": "low"}
        notes.append("no data found in the repo or README; check the paper's data availability statement")

    # ---- licence, published
    lic_gate, spdx, lic_path = _licence_gate(owner, name, sha, log, notes)

    # ---- downloads (inert bytes only)
    staging_dir, downloads = None, []
    if download:
        staging_dir = STAGING / f"{owner}__{name}__{sha[:7]}"
        cap = int(max_download_mb * 1_000_000)
        plan = []
        if w and weights_gate["pass"]:
            plan.append(("weights", w[0]["url"], w[0]["path"]))
        if d and data_gate["pass"]:
            plan.append(("data", d[0]["url"], d[0]["path"]))
        if lic_path:
            plan.append(("licence", raw_url(lic_path), lic_path))
        for role, url, path in plan:
            dest = staging_dir / role / PurePosixPath(path).name
            rec = _download_lfs_aware(url, dest, owner, name, sha, path, log, cap)
            downloads.append({"role": role, **rec})
        _write_sums(staging_dir, downloads)

    out = {
        "gates": {"weights": weights_gate, "data": data_gate, "licence": lic_gate, "published": pub_gate},
        "licence_spdx": spdx,
        "links": {
            "weights": [{k: c.get(k) for k in ("source", "path", "url", "evidence_url", "bytes", "score", "released")} for c in w[:5]]
                       + w_links[:5],
            "data": [{k: c.get(k) for k in ("source", "path", "url", "evidence_url", "bytes", "score", "released")} for c in d[:5]]
                    + d_links[:5] + [{"source": "readme accession", "id": a} for a in accessions],
            "licence": lic_gate["evidence_url"],
            "paper": f"https://doi.org/{paper_info['doi']}" if paper_info.get("doi") else paper,
        },
        "downloads": downloads,
        "paper": {**paper_info, "statement_check": statement.get("status")},
        "repo": {"url": f"https://github.com/{owner}/{name}", "default_branch": branch, "commit": sha,
                 "archived": bool(meta.get("archived"))},
        "staging_dir": str(staging_dir) if staging_dir else None,
        "notes": notes,
    }
    if staging_dir:
        (staging_dir / "stage_report.json").write_text(json.dumps(out, indent=2))
    return out


def _download_lfs_aware(url, dest, owner, name, sha, path, log, cap) -> dict:
    rec = fetch_file(url, dest, log, max_bytes=cap)
    if rec["ok"] and rec["bytes"] < 1024:
        head = dest.read_bytes()[:64]  # reading bytes only, never loading
        if head.startswith(b"version https://git-lfs"):
            dest.chmod(0o644)
            dest.unlink()
            lfs = f"https://media.githubusercontent.com/media/{owner}/{name}/{sha}/{urllib.parse.quote(path)}"
            rec = fetch_file(lfs, dest, log, max_bytes=cap)
            rec["note"] = "git-lfs pointer resolved"
    return rec


def _write_sums(staging_dir: Path, downloads: list[dict]) -> None:
    ok = [x for x in downloads if x["ok"]]
    if ok:
        lines = [f"{x['sha256']}  {Path(x['path']).relative_to(staging_dir)}" for x in ok]
        (staging_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    from ..checkpoints import ask, gate_report
    import jsonschema

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paper", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--max-download-mb", type=float, default=200)
    ap.add_argument("--json", help="also write the stage output JSON here")
    a = ap.parse_args(argv)

    log = RunLog(model=None, base_url=None, tag="stage")
    args = {"paper": a.paper, "repo": a.repo, "download": not a.no_download, "max_download_mb": a.max_download_mb}
    log.event("tool_call", tool=NAME, args=args, caller="cli")
    try:
        out = run(log=log, **args)
        jsonschema.validate(out, OUTPUT_SCHEMA)
    except Exception as e:
        log.close(status="error", error=f"{type(e).__name__}: {e}")
        print(f"stage failed: {e}", file=sys.stderr)
        return 1
    log.event("tool_result", tool=NAME, result=out)
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=2))
    decision = ask(1, "gate report", gate_report(out), log)
    log.close(status=f"checkpoint 1: {decision}")
    print(f"\nlog: {log.path}")
    return 0 if decision == "go" else 2


if __name__ == "__main__":
    sys.exit(main())
