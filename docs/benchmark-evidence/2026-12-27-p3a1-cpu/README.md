# P3A.1 CPU-stage evidence (2026-12-27)

Scope approved by Rao for the CPU stage only: lab, tests, docs and
evidence files. This is external approval recorded in trusted
context, not retroactive authorization; global GaCP policy unchanged.

- Candidate C (explicit FP32 loader under global FP16) implemented in
  the in-process probe with reload-factory, all-parameter+buffer
  comparison, during-decode dtype observation, per-fixture gate,
  execution-cache verification and unique output names.
- B's T4 FAIL (weights rounded at load) is preserved in
  `../2026-12-27-p3a-vae/`; tolerance unchanged.
- No Colab/compute units used in this stage. Gate for C: **PENDING**
  until a separately approved T4 run. Production MOSS FP32 and the
  current restart behavior are untouched. No P3B.
