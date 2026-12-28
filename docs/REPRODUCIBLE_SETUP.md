# Reproducible setup (S1)

Source of truth: `config/upstream_manifest.json`.

| Component | Pin | Evidence |
| :--- | :--- | :--- |
| ComfyUI | 0.50.0 @ `3640a9fa3db75e9cfc47a5f6f80e20f0ed6008ed` | Proven in the 2026-12-27 T4 P1/P2/P3 benchmarks. This is post-tag master (v0.50.0 tag is `908b255d`); `__version__` is still 0.50.0. |
| ComfyUI-GGUF | `6ea2651e7df66d7585f6ffee804b20e92fb38b8a` | No GGUF SHA was recorded in benchmark evidence. Candidate audited statically (Wan upstream; Krea2 via the local allowlist patch). **Proven** in S2 native T4 smoke (Krea2 G2 + Wan G5, 2026-12-29); see docs/benchmark-evidence/2026-12-29-s2-smoke/. |
| comfy-kitchen | 0.2.45 | T4-proven; no unbounded upgrade. |

Fresh installs fetch the exact SHA, verify HEAD, and record a Studio-managed
marker next to the checkout. Existing checkouts that are foreign, dirty, at a
different SHA, or incomplete fail closed with recovery instructions; setup
never hard-resets, deletes, or overwrites them, and never falls back to
latest. The Krea2 allowlist patch is idempotent and managed-checkout only.

Dependencies: `requirements.txt` holds exact candidate direct pins,
`constraints-colab.txt` the Colab Python 3.13 candidate set (including
ComfyUI's pinned requirements), and `constraints-ci.txt` the CPU Python 3.12
CI subset. Before installing, bootstrap snapshots the installed
torch/torchvision/torchaudio/triton/xformers and NVIDIA CUDA packages into a
runtime constraints file, runs `pip install --dry-run --report`, and aborts
if the plan would install or change any protected package. Batch and
per-package retries use identical constraints. `pip check` conflicts are
compared before/after so pre-existing conflicts are distinguished from new
ones; unavailable optional packages are recorded, never silently substituted.

Upgrade: change the manifest/constraints in a PR, run CI, then S2 GPU smoke.
Rollback: revert that PR and move the managed checkout aside yourself; setup
will not downgrade an existing checkout silently.

Follow-up hardening: the pip report must exist and be well-formed, and any
install/reinstall action for a protected package is rejected even at the
same version. The whole mandatory set is validated before installing; a
mandatory resolution failure installs nothing and never retries partially.
Optional packages are attempted separately afterwards. GGUF `loader.py`
must byte-match the upstream blob or the exact deterministic Krea2 patch
result; other changes are rejected untouched. Legacy `moss-image` and
legacy `ComfyUI-GGUF` directories/symlinks are never auto-deleted or
modified; conflicts fail closed for manual recovery. CI installs its CPU
subset with `-c constraints-ci.txt` and prints the installed versions.

S1.2 Colab-compatible pins + projected gate: `huggingface-hub==1.33.0`,
`transformers==5.24.1`, `numpy==2.4.6`, and `protobuf==6.33.6` match the
preinstalled Colab runtime (the earlier hub 2.8.0 / numpy 2.5.5 /
protobuf 7.37.0 pins broke preinstalled datasets/numba/ydf, found by the
S2 setup gate). Before installing, the dry-run report is overlaid on the
installed metadata and every active (marker-aware) requirement is
evaluated; a mandatory plan that would introduce a new conflict aborts
before anything installs, an optional package that would conflict is
skipped with the reason recorded after a fresh dry-run against the
post-mandatory state (with mandatory requirements re-validated, so an
optional plan cannot break them), and malformed metadata/reports fail
closed. Requirement, version, specifier, and marker evaluation use the
official `packaging` library (PEP 440/508), matching `pip check`
semantics; `packaging` is verified before the gate runs and is never
installed silently -- if it is unavailable the gate fails closed with a
clear message. Pre-existing conflicts (e.g. ipython -> jedi on Colab)
are reported separately and never attributed to the plan, but only
while their state is unchanged: the same conflict breaking differently
after the plan counts as new.

S1.3 UMT5 SentencePiece compatibility: `sentencepiece==0.2.2` in
`requirements.txt` and `constraints-colab.txt` (protobuf stays
`6.33.6` for preinstalled ydf). The 0.2.3 wheel's generated
`sentencepiece_model_pb2` was built with protobuf gencode 7.36.1 and
refuses the 6.33.6 runtime, which broke the Wan UMT5 GGUF tokenizer
in S2 after a 16.35 GB download; the 0.2.2 wheel (official cp313
manylinux) has no such runtime-version gate and satisfies
transformers (`sentencepiece!=0.1.92,>=0.1.91`) and the unpinned
ComfyUI/ComfyUI-GGUF requirements. Right after the guarded install,
setup runs a SentencePiece preflight in a fresh interpreter: import
`sentencepiece_model_pb2`, ModelProto serialize/parse roundtrip, and
SentencePieceProcessor load + encode. A binding mismatch now fails
setup in seconds, before any model download.
