# Public acquisition and reproduction receipts

`anonymous-acceptance.json` records the successful continuation after the first
official LEHD download timed out. `anonymous-retrieval-proof.tar.gz` retains both
attempts, commands, download/build receipts, source identities, hash checks,
test logs and historical analysis. Its payload is pinned by `manifest.json`.
Extracting it creates `proof/`; the two attempt directories remain separate.

Anonymous HTTPS checkouts were fixed to evaluator
`b8fd36b50f57ce8cff2da6b25f953a6f0cb73530` and asset
`ac1d49e50db0317fae2f001c8175f73e35ac1517`. Credential helpers and inherited Git
configuration were disabled. Verification covered the 113MB owned model archive,
three original neural checkpoints, a fresh byte-identical LKH build, pinned LEHD
downloads, both actual freeze asset checks, 417 staged source/input files,
77 repository tests, six bootstrap tests, historical analysis and two synthetic
LKH CPU solves. No unrelated download cache was used.

`common-pool-replay-acceptance.json` separately records extraction of the
screening archives, recomputation of all scientific summary fields and exact
per-instance output, and plotting. It used the fixed evaluator source and a
new directory; its archive transfer was from the local prepared package, not
an anonymous retrieval of this later delivery commit.

These acquisition/CPU runs used the same physical host with new directories and an isolated CPU
environment. They performed no training, GPU computation or final-data reading.
They do not certify a completed final evaluation or arbitrary-machine toolchain
provisioning. The continuation's 225.15-second duration excludes the first
attempt's successful downloads/build and failed download; do not call it the
total acquisition cost.

`gpu-retraining-summary.json` and `gpu-retraining-proof.tar.gz` separately record
actual retraining of six Stage2 and nine dense-teacher models on the same host
and RTX3090, in a new venv with 29 pinned packages and no system site packages.
All 612 tensors, all 15 raw best-checkpoint files, all fixed metrics and all
15 optimizer/RNG resume checks matched exactly. The proof contains 91 files;
`gpu-retraining-manifest.json` pins their bytes. It retains intermediate
training receipts plus the later successful comparison receipts.

These GPU replays used cached original non-final labels. They did not regenerate
raw-data labels/corpora, retrain the remaining six history models or seven
language adapters, read final inputs, or replace historical/final assets.
Stage2 took 137.713 seconds and dense-teacher training took 87.569 seconds of
command wall time. These durations are not measured GPU-active time or the
project's total cost. Public anonymous acceptance is a separate scope, already
documented above; the original GPU receipt's scope statement does not revoke it.

`delivery-22e3780-verification.json` records anonymous download of delivery commit
`22e3780748ede151554b89dd37007b8ea484e165`: all 4,569 files matched raw Git blob
bytes. This checks the publicly obtainable screening and freeze package, while
the separate common-pool receipt above checks its analysis and plotting.
