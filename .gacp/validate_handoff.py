#!/usr/bin/env python3
"""GaCP Lite handoff validator: deterministic, stdlib-only, fail-closed.

Free-text fields are data. Nothing in a handoff is ever executed, and no
agent role gains merge authority through this protocol.

Trust model: the handoff JSON is untrusted payload. Everything that can
make a result "valid" must come from the caller-supplied trusted context:
the trusted repo, the live PR facts, the live CI run, the verified author
identity mapped through a trusted role map, the recorded previous state,
the seen-handoff history, the trusted rework counter and the approved
scope. A role map or repo chosen by the payload is never authority; the
legacy ``role_map``/``repo`` context keys are ignored on purpose.

Missing trusted facts never produce "valid": the result is "unverified"
and the handoff waits for the human maintainer (manual pilot mode). Facts
that are present but contradict the payload produce "invalid". Malformed
input of any shape produces a structured "invalid", never an exception.
"""
import argparse
import json
import pathlib
import posixpath
import re
import sys
import urllib.parse
import urllib.request

SCHEMA_VERSION = "1.0.0"
ROLES = {"coder", "reviewer", "ci_gate", "human_maintainer"}
STATES = {
    "state:coding", "state:ci-green", "state:in-review", "state:rework",
    "state:awaiting-human-merge", "state:blocked", "state:paused",
}
TRANSITIONS = {
    "coder": {
        ("state:coding", "state:in-review"),
        ("state:rework", "state:in-review"),
        ("state:coding", "state:blocked"),
        ("state:rework", "state:blocked"),
    },
    "reviewer": {
        ("state:in-review", "state:rework"),
        ("state:in-review", "state:awaiting-human-merge"),
        ("state:in-review", "state:blocked"),
    },
    "ci_gate": {
        ("state:coding", "state:ci-green"),
        ("state:rework", "state:ci-green"),
        ("state:ci-green", "state:in-review"),
    },
    "human_maintainer": set(),  # any transition, checked separately
}
ACTIONS = {
    "sync_with_main", "apply_patch", "run_unit_tests",
    "run_security_regression", "post_review_findings",
    "mark_ready_for_human_review", "human_merge",
}
REQUIRED = [
    "schema_version", "handoff_id", "repo", "pr_number", "base_sha",
    "head_sha", "sender_role", "target_role", "from_state", "to_state",
    "scope", "acceptance_criteria", "rework_cycle", "merge_allowed",
    "allowed_actions", "summary", "evidence", "known_limitations",
]
EVIDENCE_REQUIRED = ["tests_passed", "tests_failed", "tests_skipped",
                     "ci_run_url"]
CI_REQUIRED_STATES = ("state:ci-green", "state:in-review",
                      "state:awaiting-human-merge")
CI_WORKFLOW_PATH = ".github/workflows/ci.yml"
CI_EVENT = "pull_request"
MAX_REWORK = 3
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
ID_RE = re.compile(r"^[A-Za-z0-9._-]{6,64}$")
REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
DRIVE_RE = re.compile(r"^[A-Za-z]:")


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_str_list(value):
    return isinstance(value, list) and all(isinstance(v, str) for v in value)


def _scope_path_error(path):
    """Return an error string if a scope path is not a safe relative path."""
    if not isinstance(path, str) or not path:
        return "scope entries must be non-empty strings"
    if "\x00" in path or "\\" in path:
        return f"scope path must use forward slashes: {path!r}"
    if path.startswith(("/", "~")) or DRIVE_RE.match(path):
        return f"absolute scope path rejected: {path!r}"
    parts = path.split("/")
    if any(part == ".." for part in parts):
        return f"scope path traversal rejected: {path!r}"
    if any(part in ("", ".") for part in parts[:-1]) or path in (".", "./"):
        return f"scope path is not normalized: {path!r}"
    normalized = posixpath.normpath(path)
    if normalized.startswith("../") or normalized == ".." or \
            normalized.startswith("/"):
        return f"scope path escapes the repository: {path!r}"
    return None


def _within_approved(path, approved):
    target = posixpath.normpath(path)
    for entry in approved:
        base = posixpath.normpath(entry)
        if target == base or target.startswith(base + "/"):
            return True
    return False


def validate(handoff, context):
    """Return {"status": valid|invalid|unverified, "errors": [...]}.

    Never raises on malformed input.
    """
    try:
        return _validate(handoff, context)
    except Exception as exc:  # malformed shapes must stay structured
        return {"status": "invalid",
                "errors": [f"malformed input rejected: {type(exc).__name__}"]}


def _validate(handoff, context):
    errors = []       # present-but-wrong facts -> invalid
    unverified = []   # missing trusted facts -> unverified, wait for human
    if not isinstance(handoff, dict):
        return {"status": "invalid", "errors": ["handoff must be a JSON object"]}
    if not isinstance(context, dict):
        return {"status": "invalid", "errors": ["context must be a JSON object"]}
    if not all(isinstance(k, str) for k in handoff):
        return {"status": "invalid", "errors": ["handoff keys must be strings"]}

    for field in REQUIRED:
        if field not in handoff:
            errors.append(f"missing required field: {field}")
    extra = set(handoff) - set(REQUIRED)
    if extra:
        errors.append(f"unknown fields: {sorted(extra)}")
    if errors:
        return {"status": "invalid", "errors": errors}

    # --- Structural / type validation, always before any set lookup. ---
    if handoff["schema_version"] != SCHEMA_VERSION:
        errors.append("unsupported schema_version")
    if not isinstance(handoff["handoff_id"], str) or \
            not ID_RE.match(handoff["handoff_id"]):
        errors.append("invalid handoff_id")
    if not isinstance(handoff["repo"], str) or not REPO_RE.match(handoff["repo"]):
        errors.append("invalid repo")
    if not _is_int(handoff["pr_number"]) or handoff["pr_number"] < 1:
        errors.append("invalid pr_number")
    for field in ("base_sha", "head_sha"):
        if not isinstance(handoff[field], str) or not SHA_RE.match(handoff[field]):
            errors.append(f"invalid {field}")
    for field in ("sender_role", "target_role"):
        if not isinstance(handoff[field], str) or handoff[field] not in ROLES:
            errors.append(f"invalid {field}")
    for field in ("from_state", "to_state"):
        if not isinstance(handoff[field], str) or handoff[field] not in STATES:
            errors.append(f"invalid {field}")
    scope = handoff["scope"]
    if not isinstance(scope, list) or not scope:
        errors.append("scope must be a non-empty list of paths")
        scope = []
    else:
        for entry in scope:
            problem = _scope_path_error(entry)
            if problem:
                errors.append(problem)
        if len(set(s for s in scope if isinstance(s, str))) != len(scope):
            errors.append("scope entries must be unique")
    if not _is_str_list(handoff["acceptance_criteria"]) or \
            not handoff["acceptance_criteria"] or \
            not all(handoff["acceptance_criteria"]):
        errors.append("acceptance_criteria must be a non-empty list of strings")
    if not _is_int(handoff["rework_cycle"]) or \
            not 0 <= handoff["rework_cycle"] <= MAX_REWORK:
        errors.append("rework_cycle must be an integer in 0..3 (circuit breaker)")
    if not isinstance(handoff["merge_allowed"], bool):
        errors.append("merge_allowed must be boolean")
    actions = handoff["allowed_actions"]
    if not _is_str_list(actions) or not actions or \
            len(set(actions)) != len(actions) or not set(actions) <= ACTIONS:
        errors.append("invalid allowed_actions")
        actions = [a for a in actions if isinstance(a, str)] \
            if isinstance(actions, list) else []
    if not isinstance(handoff["summary"], str) or \
            not 10 <= len(handoff["summary"]) <= 500:
        errors.append("summary must be 10..500 characters")
    if not _is_str_list(handoff["known_limitations"]):
        errors.append("known_limitations must be a list of strings")
    evidence = handoff["evidence"]
    if not isinstance(evidence, dict) or \
            not all(isinstance(k, str) for k in evidence):
        errors.append("evidence must be an object")
        evidence = {}
    else:
        for field in EVIDENCE_REQUIRED:
            if field not in evidence:
                errors.append(f"missing evidence field: {field}")
        extra_evidence = set(evidence) - set(EVIDENCE_REQUIRED)
        if extra_evidence:
            errors.append(f"unknown evidence fields: {sorted(extra_evidence)}")
    for field in ("tests_passed", "tests_failed", "tests_skipped"):
        if field in evidence and (not _is_int(evidence[field])
                                  or evidence[field] < 0):
            errors.append(f"evidence.{field} must be a non-negative integer")
    if "ci_run_url" in evidence and (
            not isinstance(evidence["ci_run_url"], str) or
            not evidence["ci_run_url"].startswith("https://github.com/")):
        errors.append("evidence.ci_run_url must be a github.com URL")
    if errors:
        return {"status": "invalid", "errors": errors}

    sender = handoff["sender_role"]
    if sender != "human_maintainer":
        if handoff["merge_allowed"]:
            errors.append("non-human sender may not set merge_allowed")
        if "human_merge" in actions:
            errors.append("non-human sender may not request human_merge")
        if (handoff["from_state"], handoff["to_state"]) not in TRANSITIONS[sender]:
            errors.append(f"transition not allowed for {sender}")
    if handoff["to_state"] == "state:paused" and sender != "human_maintainer":
        errors.append("only the human maintainer may pause")

    # --- Trusted repo binding: payload repo is never authority. ---
    trusted_repo = context.get("trusted_repo")
    if trusted_repo is None:
        unverified.append("trusted repo not supplied; awaiting maintainer")
    elif not isinstance(trusted_repo, str) or not REPO_RE.match(trusted_repo):
        errors.append("trusted_repo in context is malformed")
    elif trusted_repo != handoff["repo"]:
        errors.append("repo does not match trusted repo")

    # --- Live PR facts from trusted context. ---
    pr = context.get("pr")
    if pr is None:
        unverified.append("live PR facts unavailable; awaiting maintainer")
        pr = {}
    elif not isinstance(pr, dict):
        errors.append("context pr must be an object")
        pr = {}
    for field, expected in (("number", handoff["pr_number"]),
                            ("base_sha", handoff["base_sha"]),
                            ("head_sha", handoff["head_sha"])):
        if field not in pr:
            unverified.append(f"live PR {field} unavailable; awaiting maintainer")
        elif pr[field] != expected:
            errors.append(f"stale or mismatched PR {field}")
    if "repo" not in pr:
        unverified.append("live PR repo unavailable; awaiting maintainer")
    elif isinstance(trusted_repo, str) and pr["repo"] != trusted_repo:
        errors.append("live PR repo does not match trusted repo")
    if "head_repo" in pr and isinstance(trusted_repo, str) and \
            pr["head_repo"] != trusted_repo:
        unverified.append("PR head is from another repo; awaiting maintainer")
    if "state" not in pr:
        unverified.append("live PR state unavailable; awaiting maintainer")
    elif pr["state"] != "open":
        errors.append("PR is not open")
    if "labels" not in pr:
        unverified.append("live PR labels unavailable; pause state unverified")
    elif not _is_str_list(pr["labels"]):
        errors.append("context pr labels must be a list of strings")
    elif "state:paused" in pr["labels"] and sender != "human_maintainer":
        errors.append("manual pause active (state:paused label)")

    # --- History: previous state, replay set, trusted rework counter. ---
    if "previous_state" not in context or context["previous_state"] is None:
        unverified.append("previous state unavailable; awaiting maintainer")
    elif not isinstance(context["previous_state"], str) or \
            context["previous_state"] not in STATES:
        errors.append("context previous_state is malformed")
    elif context["previous_state"] != handoff["from_state"]:
        errors.append("from_state does not match recorded previous state")

    if "seen_handoff_ids" not in context or context["seen_handoff_ids"] is None:
        unverified.append("handoff history unavailable; replay unverified")
    elif not _is_str_list(context["seen_handoff_ids"]):
        errors.append("context seen_handoff_ids must be a list of strings")
    elif handoff["handoff_id"] in context["seen_handoff_ids"]:
        errors.append("replayed handoff_id")

    if "previous_rework_cycle" not in context or \
            context["previous_rework_cycle"] is None:
        unverified.append("trusted rework counter unavailable; "
                          "awaiting maintainer")
    elif not _is_int(context["previous_rework_cycle"]) or \
            not 0 <= context["previous_rework_cycle"] <= MAX_REWORK:
        errors.append("context previous_rework_cycle is malformed")
    else:
        previous_cycle = context["previous_rework_cycle"]
        cycle = handoff["rework_cycle"]
        if handoff["to_state"] == "state:rework":
            if cycle != previous_cycle + 1:
                errors.append("entering rework must increment rework_cycle "
                              "by exactly 1 from the trusted counter")
        elif sender == "human_maintainer":
            pass  # only the maintainer may reset the counter
        elif cycle != previous_cycle:
            errors.append("rework_cycle must equal the trusted counter "
                          "outside a rework transition (no reset/increment)")

    # --- Approved scope from trusted context. ---
    approved_scope = context.get("approved_scope")
    if approved_scope is None:
        unverified.append("approved scope unavailable; awaiting maintainer")
    elif not _is_str_list(approved_scope) or not approved_scope or \
            any(_scope_path_error(entry) for entry in approved_scope):
        errors.append("context approved_scope is malformed")
    else:
        for entry in scope:
            if not _within_approved(entry, approved_scope):
                errors.append(f"scope target outside approved scope: {entry!r}")

    # --- Live CI binding and test-count proof. ---
    ci = context.get("ci")
    if ci is None:
        ci = {}
    elif not isinstance(ci, dict):
        errors.append("context ci must be an object")
        ci = {}
    if handoff["to_state"] in CI_REQUIRED_STATES:
        expected_ci = {
            "repo": trusted_repo,
            "head_sha": handoff["head_sha"],
            "workflow_path": CI_WORKFLOW_PATH,
            "event": CI_EVENT,
            "conclusion": "success",
            "run_url": evidence["ci_run_url"],
        }
        for field, expected in expected_ci.items():
            if field not in ci or ci[field] is None:
                unverified.append(f"live CI {field} unavailable; "
                                  "awaiting maintainer")
            elif expected is not None and ci[field] != expected:
                errors.append(f"live CI {field} does not match this handoff")
        if "pull_request_numbers" not in ci or \
                ci["pull_request_numbers"] is None:
            unverified.append("live CI pull-request association unavailable; "
                              "awaiting maintainer")
        elif not isinstance(ci["pull_request_numbers"], list) or \
                not all(_is_int(n) for n in ci["pull_request_numbers"]):
            errors.append("context ci pull_request_numbers is malformed")
        elif handoff["pr_number"] not in ci["pull_request_numbers"]:
            errors.append("live CI run is not associated with this PR")
        if evidence["tests_failed"] != 0:
            errors.append("tests_failed must be 0 for this transition")
    # Claimed test counts are only proven by trusted verified counts; a
    # successful run URL alone never proves the numbers.
    for field in ("tests_passed", "tests_failed", "tests_skipped"):
        verified_field = f"verified_{field}"
        if verified_field not in ci or ci[verified_field] is None:
            unverified.append(f"evidence.{field} is unproven; "
                              "awaiting maintainer")
        elif not _is_int(ci[verified_field]) or ci[verified_field] < 0:
            errors.append(f"context ci {verified_field} is malformed")
        elif ci[verified_field] != evidence[field]:
            errors.append(f"evidence.{field} does not match verified count")

    # --- Identity: verified author + trusted role map only. ---
    author = context.get("author_login")
    association = context.get("author_association")
    role_map = context.get("trusted_role_map")
    if role_map is not None and (not isinstance(role_map, dict) or not all(
            isinstance(k, str) and isinstance(v, str)
            for k, v in role_map.items())):
        errors.append("context trusted_role_map is malformed")
        role_map = None
    if author is not None and not isinstance(author, str):
        errors.append("context author_login is malformed")
    if association is not None and not isinstance(association, str):
        errors.append("context author_association is malformed")
    if errors:
        return {"status": "invalid", "errors": errors}
    if association not in ("OWNER", "MEMBER", "COLLABORATOR"):
        unverified.append("author association is not trusted; "
                          "awaiting maintainer")
    if not role_map:
        unverified.append("trusted role map is empty or unavailable; "
                          "identity unverified, awaiting maintainer")
    elif not author:
        unverified.append("verified author login unavailable; "
                          "awaiting maintainer")
    elif role_map.get(author) is None:
        unverified.append("author identity cannot be distinguished; "
                          "awaiting maintainer")
    elif role_map[author] != sender:
        unverified.append("claimed sender_role does not match verified "
                          "author role")
    if unverified:
        return {"status": "unverified", "errors": unverified}
    return {"status": "valid", "errors": []}


def fetch_live_context(repo, pr_number, token=None):
    """Fetch live PR/CI facts from the GitHub API (read-only).

    ``repo`` and ``pr_number`` are trusted caller inputs; they must never
    be taken from the handoff payload. The CI run is selected by workflow
    path, event, head SHA and PR association, never by workflow name.
    Test counts are not provable from the runs API, so they are left
    absent and the validator reports them unverified.
    """
    def get(path):
        req = urllib.request.Request(
            f"https://api.github.com{path}",
            headers={"Accept": "application/vnd.github+json",
                     **({"Authorization": f"Bearer {token}"} if token else {})})
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read())

    pr = get(f"/repos/{repo}/pulls/{pr_number}")
    head_sha = pr["head"]["sha"]
    query = urllib.parse.urlencode(
        {"head_sha": head_sha, "event": CI_EVENT, "per_page": 50})
    runs = get(f"/repos/{repo}/actions/runs?{query}")
    ci = {}
    for run in runs.get("workflow_runs", []):
        associated = [entry.get("number") for entry in
                      run.get("pull_requests") or [] if isinstance(entry, dict)]
        if run.get("path") == CI_WORKFLOW_PATH and \
                run.get("event") == CI_EVENT and \
                run.get("head_sha") == head_sha and \
                pr_number in associated:
            ci = {"repo": repo,
                  "conclusion": run.get("conclusion"),
                  "head_sha": run.get("head_sha"),
                  "workflow_path": run.get("path"),
                  "event": run.get("event"),
                  "pull_request_numbers": associated,
                  "run_url": run.get("html_url")}
            break
    return {
        "trusted_repo": repo,
        "pr": {"number": pr["number"], "repo": repo,
               "head_repo": (pr["head"].get("repo") or {}).get("full_name"),
               "base_sha": pr["base"]["sha"],
               "head_sha": head_sha, "state": pr["state"],
               "labels": [label["name"] for label in pr.get("labels", [])]},
        "ci": ci,
    }


def _load_policy():
    policy_path = pathlib.Path(__file__).resolve().parent / "policy.json"
    try:
        policy = json.loads(policy_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return policy if isinstance(policy, dict) else {}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("handoff", help="handoff JSON file")
    parser.add_argument("--context", help="trusted context JSON file")
    parser.add_argument("--live", action="store_true",
                        help="fetch live PR/CI facts from the GitHub API")
    parser.add_argument("--repo",
                        help="trusted repo owner/name (required with --live)")
    parser.add_argument("--pr", type=int,
                        help="trusted PR number (required with --live)")
    parser.add_argument("--token", help="GitHub token for --live (read-only use)")
    args = parser.parse_args(argv)
    try:
        with open(args.handoff, encoding="utf-8") as fh:
            handoff = json.load(fh)
        context = {}
        if args.context:
            with open(args.context, encoding="utf-8") as fh:
                context = json.load(fh)
    except (OSError, ValueError) as exc:
        print(json.dumps({"status": "invalid",
                          "errors": [f"unreadable JSON input: {exc}"]},
                         indent=2))
        return 2
    if not isinstance(context, dict):
        print(json.dumps({"status": "invalid",
                          "errors": ["context must be a JSON object"]},
                         indent=2))
        return 2
    # Authority comes from the checked-in policy and explicit trusted CLI
    # inputs, never from payload/context-chosen role maps or repos.
    policy = _load_policy()
    context.pop("role_map", None)
    context["trusted_role_map"] = policy.get("role_map") or {}
    if args.repo:
        context["trusted_repo"] = args.repo
    elif isinstance(policy.get("repo"), str):
        context["trusted_repo"] = policy["repo"]
    if "approved_scope" not in context and policy.get("approved_scope"):
        context["approved_scope"] = policy["approved_scope"]
    if args.live:
        if not args.repo or not args.pr:
            parser.error("--live requires trusted --repo and --pr; "
                         "they are never taken from the handoff payload")
        try:
            live = fetch_live_context(args.repo, args.pr, args.token)
        except Exception as exc:
            print(json.dumps({"status": "unverified",
                              "errors": [f"live facts unavailable: {exc}"]},
                             indent=2))
            return 3
        context = {**context, **live,
                   "trusted_role_map": context["trusted_role_map"]}
    result = validate(handoff, context)
    print(json.dumps(result, indent=2))
    return {"valid": 0, "unverified": 3, "invalid": 2}[result["status"]]


if __name__ == "__main__":
    sys.exit(main())
