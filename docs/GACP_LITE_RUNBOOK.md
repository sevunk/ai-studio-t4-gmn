# GaCP Lite runbook

GitHub is the control plane for coder (Bang Oyen), reviewer (Belki) and the
human maintainer (Rao/Ibnu). Agents never merge through this protocol; the
maintainer's explicit approval is always required.

## Pieces

- `.github/workflows/ci.yml` — pull-request CI, `contents: read`, pinned
  actions, full CPU/mocked suite, browser skips reported separately.
- `.gacp/handoff.schema.json` — handoff contract.
- `.gacp/validate_handoff.py` — deterministic, stdlib-only, fail-closed
  validator. Free text is data and is never executed.
- `.gacp/policy.json` — role map and limits. The role map is empty on
  purpose: agents currently share one GitHub identity, so every handoff is
  `unverified` and waits for the maintainer until distinct verified logins
  exist.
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
python .gacp/validate_handoff.py handoff.json --context context.json --live
```

`--live` fetches PR head/base and the CI run from the GitHub API instead of
trusting agent-written counts or URLs. Exit codes: 0 valid, 3 unverified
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
