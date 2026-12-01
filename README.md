# CS5491 fixed research reproduction assets

CS5491 project repository `mant000/AI-Project`.
This branch stores owned model weights and fixed historical training inputs.
It is an asset release, not the final graded report or a claim of fresh retraining.
The final report and its graded code tag are delivered separately.

## Verify and restore

Use the exact asset commit referenced by the final code README. This branch name
is `reproduction-assets-2026-12-02-v1`; record the full commit after checkout.
Python 3.10+ and the standard library suffice for verification and assembly.
For exact LKH rebuilding, use the recorded Ubuntu 22.04 x86_64 toolchain below.
First obtain the fixed evaluator source in a separate directory:

```bash
git clone --depth 1 https://github.com/mant000/AI-Project.git research-code
git -C research-code fetch --depth 1 origin b8fd36b50f57ce8cff2da6b25f953a6f0cb73530
git -C research-code checkout --detach b8fd36b50f57ce8cff2da6b25f953a6f0cb73530
```

```bash
git clone --depth 1 --single-branch --branch reproduction-assets-2026-12-02-v1 \
  https://github.com/mant000/AI-Project.git research-assets
cd research-assets
git rev-parse HEAD
python reproduction/bootstrap_lkh.py --code ../research-code --root "$PWD/runtime"
mkdir -p "$PWD/runtime/tmp"
python assemble_assets.py --output assembled --legacy-root runtime
python ../research-code/scripts/setup_references.py --root "$PWD/runtime"
python reproduction/portable_reproduce.py stage --work "$PWD/work"
python reproduction/portable_reproduce.py preflight --work "$PWD/work" --python python
```

The bootstrap must precede model restoration: it requires a new runtime path
and refuses to overwrite existing state. It downloads the pinned LKH source,
checks all 168 files, builds on one CPU and installs only a byte-identical binary.
`setup_references.py` then reuses that binary and downloads the pinned LEHD files.
The runtime `tmp` directory is required by the LKH solver wrapper.
Model-only verification can omit both reference commands and use a fresh runtime.
The original evaluator is fixed at the commit above; this asset branch does not
replace its code or its method freeze.

`asset_manifest.json` pins every payload. The three model parts reconstruct
`own-trained-models-v1.tar.gz` (113,495,085 bytes), SHA256
`fbcc250e4b6840616b446545a26bcbb48c1b0f5ead8c74d2952d0a05d3b31118`.
They contain 28 owned models: 21 value models and seven SFT/GRPO adapters.
There are no third-party full base-model or LEHD weights in these assets.
The original archive manifest pins all 70 payload files.

`models/neural-direct-original-v1.tar.gz` additionally restores the three raw
Transformer checkpoints required by the original final freeze. The helper
checks all bytes before writing `runtime/checkpoints/stage2/training-v1/`.
Use `--legacy-root "$PWD/runtime"` with the frozen NeuralDirect evaluator.
The compact archive and raw checkpoints encode the same three model tensors,
but their asset representations differ; they are not silently interchangeable
under the frozen protocol. Raw files preserve the original optimizer and RNG
state; compact exports are inference assets, not training-resume checkpoints.

## Historical training

Read `reproduction/REPRODUCTION_DRAFT.txt` for exact commands and limitations.
Its historical statement that public asset access was pending describes the
prepublication audit; this asset branch supplies those files. All training
commands still require actual environment/model checks and retained run records.

Stage2 training source is pinned to
`a284c877caed5bcec0e39b74d520f5114175d8eb`; later teacher/SFT/GRPO/history source
is pinned to `4df8d035200e9eb28c80c5e30709fd76d336d53f`. Source archives preserve
the recorded bytes. Cached inputs are explicitly restricted to non-final roles.
`source_and_input_archives.json` binds 417 source/input files.

Stage/preflight passed in a new Linux directory. Rebuilding 4,992 non-final
project inputs from the two full hash-verified author training files reproduced
SHA256 `43be012d1ec09a869b5071b10def2f90a1d55a1784f5ca819ddbdafb3fbab32f`.
This verifies input reconstruction, not execution of the training jobs.
The helpers do not read final instances, tune final methods or train by default.

Retrieve third-party data and model assets from their pinned original sources
using the research code. Qwen, LEHD and LKH retain their original licenses.
LKH is rebuilt from its pinned source; no third-party binary is distributed here.
The public bootstrap uses the fixed compiler-path mapping and rejects any
binary that does not match the original frozen SHA256.
The required compiler is GCC 11.4.0, binutils 2.38, and glibc 2.35 on Ubuntu 22.04;
exact package versions and 13 toolchain-file hashes are embedded in
`reproduction/bootstrap_lkh.py`. A different package build is rejected before
compilation. The helper does not install or downgrade system packages. The
recorded toolchain reproduced the frozen 2,160,928-byte binary in 41.356 seconds
from a new directory and a fresh source download. This is a same-host rebuild,
not a claim that arbitrary Linux distributions reproduce identical debug bytes.

## Scope and provenance

The associated frozen evaluator commit is
`b8fd36b50f57ce8cff2da6b25f953a6f0cb73530`. The original primary protocol SHA256
is `f8632ebd68ce0d2c0196cf8fead17fdc16af224276486a318827d3982665f6ad`.
These assets do not change that protocol, method selection or seed set.
Final-test records, full source datasets, credentials, reports and document
authoring tools are not included in this branch.
