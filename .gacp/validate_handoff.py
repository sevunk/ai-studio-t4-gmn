#!/usr/bin/env python3
"""GaCP Lite handoff validator: deterministic, stdlib-only, fail-closed.

Free-text fields are data. Nothing in a handoff is ever executed, and no
agent role gains merge authority through this protocol. Identity comes from
verified GitHub metadata supplied by the caller (comment author login and
association), never from the sender_role claimed inside the JSON. When the
author cannot be mapped to a distinct role, the result is "unverified" and
the handoff waits for the human maintainer.
"""
import argparse
import json
import re
import sys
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
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
ID_RE = re.compile(r"^[A-Za-z0-9._-]{6,64}$")
REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def validate(handoff, context):
    """Return {"status": valid|invalid|unverified, "errors": [...]}."""
    errors = []
    if not isinstance(handoff, dict):
        return {"status": "invalid", "errors": ["handoff must be a JSON object"]}
    if not isinstance(context, dict):
        return {"status": "invalid", "errors": ["context must be a JSON object"]}

    for field in REQUIRED:
        if field not in handoff:
            errors.append(f"missing required field: {field}")
    extra = set(handoff) - set(REQUIRED)
    if extra:
        errors.append(f"unknown fields: {sorted(extra)}")
    if errors:
        return {"status": "invalid", "errors": errors}

    if handoff["schema_version"] != SCHEMA_VERSION:
        errors.append("unsupported schema_version")
    if not isinstance(handoff["handoff_id"], str) or not ID_RE.match(handoff["handoff_id"]):
        errors.append("invalid handoff_id")
    if not isinstance(handoff["repo"], str) or not REPO_RE.match(handoff["repo"]):
        errors.append("invalid repo")
    if not _is_int(handoff["pr_number"]) or handoff["pr_number"] < 1:
        errors.append("invalid pr_number")
    for field in ("base_sha", "head_sha"):
        if not isinstance(handoff[field], str) or not SHA_RE.match(handoff[field]):
            errors.append(f"invalid {field}")
    if handoff["sender_role"] not in ROLES:
        errors.append("invalid sender_role")
    if handoff["target_role"] not in ROLES:
        errors.append("invalid target_role")
    if handoff["from_state"] not in STATES or handoff["to_state"] not in STATES:
        errors.append("invalid state")
    if not isinstance(handoff["scope"], list) or not handoff["scope"] or \
            not all(isinstance(s, str) and s for s in handoff["scope"]):
        errors.append("scope must be a non-empty list of paths")
    if not isinstance(handoff["acceptance_criteria"], list) or \
            not handoff["acceptance_criteria"] or \
            not all(isinstance(s, str) and s for s in handoff["acceptance_criteria"]):
        errors.append("acceptance_criteria must be a non-empty list")
    if not _is_int(handoff["rework_cycle"]) or not 0 <= handoff["rework_cycle"] <= 3:
        errors.append("rework_cycle must be an integer in 0..3 (circuit breaker)")
    if not isinstance(handoff["merge_allowed"], bool):
        errors.append("merge_allowed must be boolean")
    actions = handoff["allowed_actions"]
    if not isinstance(actions, list) or not actions or \
            len(set(actions)) != len(actions) or not set(actions) <= ACTIONS:
        errors.append("invalid allowed_actions")
    if not isinstance(handoff["summary"], str) or not 10 <= len(handoff["summary"]) <= 500:
        errors.append("summary must be 10..500 characters")
    if not isinstance(handoff["known_limitations"], list) or \
            not all(isinstance(s, str) for s in handoff["known_limitations"]):
        errors.append("known_limitations must be a list of strings")
    evidence = handoff["evidence"]
    if not isinstance(evidence, dict):
        errors.append("evidence must be an object")
        evidence = {}
    for field in ("tests_passed", "tests_failed", "tests_skipped"):
        if not _is_int(evidence.get(field)) or evidence[field] < 0:
            errors.append(f"evidence.{field} must be a non-negative integer")
    if not isinstance(evidence.get("ci_run_url"), str) or \
            not evidence["ci_run_url"].startswith("https://github.com/"):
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

    # Live PR / CI facts come from the caller-verified context, never the JSON.
    pr = context.get("pr") or {}
    if pr.get("number") != handoff["pr_number"]:
        errors.append("pr_number does not match live PR")
    if pr.get("base_sha") != handoff["base_sha"]:
        errors.append("stale base_sha")
    if pr.get("head_sha") != handoff["head_sha"]:
        errors.append("stale head_sha")
    if pr.get("state") != "open":
        errors.append("PR is not open")
    labels = pr.get("labels") or []
    if "state:paused" in labels and sender != "human_maintainer":
        errors.append("manual pause active (state:paused label)")
    if handoff["handoff_id"] in (context.get("seen_handoff_ids") or []):
        errors.append("replayed handoff_id")
    previous = context.get("previous_state")
    if previous is not None and previous != handoff["from_state"]:
        errors.append("from_state does not match recorded previous state")

    ci = context.get("ci") or {}
    if handoff["to_state"] in ("state:ci-green", "state:in-review",
                               "state:awaiting-human-merge"):
        if ci.get("conclusion") != "success":
            errors.append("CI evidence is not a successful run")
        if ci.get("head_sha") != handoff["head_sha"]:
            errors.append("CI run is not for this head_sha")
        if ci.get("run_url") != evidence["ci_run_url"]:
            errors.append("evidence.ci_run_url does not match live CI run")
        if evidence["tests_failed"] != 0:
            errors.append("tests_failed must be 0 for this transition")
    if errors:
        return {"status": "invalid", "errors": errors}

    # Identity: verified GitHub author metadata, mapped through role_map.
    author = context.get("author_login")
    association = context.get("author_association")
    role_map = context.get("role_map") or {}
    if association not in ("OWNER", "MEMBER", "COLLABORATOR"):
        return {"status": "unverified",
                "errors": ["author association is not trusted; awaiting maintainer"]}
    mapped = role_map.get(author)
    if mapped is None:
        return {"status": "unverified",
                "errors": ["author identity cannot be distinguished; awaiting maintainer"]}
    if mapped != sender:
        return {"status": "unverified",
                "errors": ["claimed sender_role does not match verified author role"]}
    return {"status": "valid", "errors": []}


def fetch_live_context(repo, pr_number, token=None):
    """Fetch live PR facts from the GitHub API (read-only)."""
    def get(path):
        req = urllib.request.Request(
            f"https://api.github.com{path}",
            headers={"Accept": "application/vnd.github+json",
                     **({"Authorization": f"Bearer {token}"} if token else {})})
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read())
    pr = get(f"/repos/{repo}/pulls/{pr_number}")
    runs = get(f"/repos/{repo}/actions/runs?head_sha={pr['head']['sha']}&per_page=20")
    ci = {}
    for run in runs.get("workflow_runs", []):
        if run.get("name") == "CI":
            ci = {"conclusion": run.get("conclusion"),
                  "head_sha": run.get("head_sha"),
                  "run_url": run.get("html_url")}
            break
    return {
        "pr": {"number": pr["number"], "base_sha": pr["base"]["sha"],
               "head_sha": pr["head"]["sha"], "state": pr["state"],
               "labels": [label["name"] for label in pr.get("labels", [])]},
        "ci": ci,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("handoff", help="handoff JSON file")
    parser.add_argument("--context", help="verified context JSON file")
    parser.add_argument("--live", action="store_true",
                        help="fetch live PR/CI facts from the GitHub API")
    parser.add_argument("--token", help="GitHub token for --live (read-only use)")
    args = parser.parse_args(argv)
    with open(args.handoff, encoding="utf-8") as fh:
        handoff = json.load(fh)
    context = {}
    if args.context:
        with open(args.context, encoding="utf-8") as fh:
            context = json.load(fh)
    if args.live:
        live = fetch_live_context(handoff["repo"], handoff["pr_number"], args.token)
        context = {**context, **live}
    result = validate(handoff, context)
    print(json.dumps(result, indent=2))
    return {"valid": 0, "unverified": 3, "invalid": 2}[result["status"]]


if __name__ == "__main__":
    sys.exit(main())
