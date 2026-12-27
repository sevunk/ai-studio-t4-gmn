# GaCP Lite runbook

GitHub is the control plane for coder (Bang Oyen), reviewer (Belki) and the
human maintainer (Rao/Ibnu). Agents never merge through this protocol; the
maintainer's explicit approval is always required.

## Pieces

- `.github/workflows/ci.yml` — pull-request CI, `contents: read`, pinned
  actions, full CPU/mocked suite, browser skips reported separately.
- `.gacp/handoff.schema.json` — handoff contract.
- `.gacp/validate_handoff.py` — deterministic, stdlib-only, fail-closed
  validator. Free text is data and is never executed. The handoff JSON is
  untrusted payload: repo, PR, base/head, identity, previous state,
  handoff history, the rework counter, approved scope and CI facts must
  all come from trusted context. A role map or repo chosen by the payload
  is ignored. Missing trusted facts yield `unverified` (wait for the
  maintainer), contradicting facts yield `invalid`, and malformed input
  of any shape yields a structured `invalid`, never a crash.
- `.gacp/policy.json` — trusted repo, default approved scope, role map
  and limits. The role map is empty on purpose: agents currently share
  one GitHub identity, so every handoff is `unverified` and waits for the
  maintainer until distinct verified logins exist. This manual
  unverified mode with maintainer approval is the pilot mode; there is
  deliberately no persistent state system yet, so whoever validates
  supplies the recorded previous state, seen handoff IDs and trusted
  rework counter — without them the result is `unverified`, not `valid`.
  Entering `state:rework` must increment the trusted counter by exactly
  one (maximum 3); agents can never reset it, only the maintainer can.
- `.gacp/examples/` — example handoffs (placeholder SHAs/URLs).

## Flow

1. Coder works on a branch, opens a Draft PR. State: `state:coding`.
2. CI runs on the PR head. Green run bound to the head SHA allows
   `state:ci-green`, then `state:in-review` with a handoff block.
3. Reviewer replies with a handoff to `state:rework` (increment
   `rework_cycle`, maximum 3) or `state:awaiting-human-merge`.
4. Maintainer reviews and merges personally. No label, check or handoff
   merges anything by itself.

Handoff blocks in PR comments use the JSON contract between
`<!-- gacp-handoff:start -->` and `<!-- gacp-handoff:end -->` markers.
Validate before acting:

```bash
python .gacp/validate_handoff.py handoff.json --context context.json
python .gacp/validate_handoff.py handoff.json --context context.json \
  --live --repo sevunk/ai-studio-t4-gmn --pr 17
```

`--live` fetches PR head/base and the CI run from the GitHub API instead of
trusting agent-written counts or URLs. The repo and PR number are trusted
CLI inputs and are never taken from the handoff payload. The CI run must
match the trusted repo, the head SHA, workflow `.github/workflows/ci.yml`,
event `pull_request`, and association with that PR — a workflow merely
named "CI" proves nothing. Claimed test counts are likewise unproven by a
successful run URL alone: without trusted verified counts they stay
`unverified`. Scope entries must be normalized relative paths (no absolute
paths, no `..` traversal) inside the approved scope from policy or the
maintainer-supplied trusted context. Exit codes: 0 valid, 3 unverified
(wait for maintainer), 2 invalid.

## Kill switch

Add the `state:paused` label to a PR. The validator rejects agent handoffs
while it is present. This is a protocol convention, not branch protection.

## Not active

Branch protection, auto-merge, webhooks, new PATs and GitHub Apps are not
enabled by this patch and need separate maintainer approval. The CI check
is advisory until the maintainer makes it required.

## Rollback

Revert the GaCP Lite PR, or delete `.github/workflows/ci.yml` and `.gacp/`.
No engine, UI, model or notebook behavior depends on these files.
