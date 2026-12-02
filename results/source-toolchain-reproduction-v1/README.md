# Official source and isolated toolchain acceptance

All six complete source files passed their original frozen sizes and SHA256s.
The official 5,842,160,744-byte Joshi carrier was freshly downloaded on the
Windows host, then uploaded and checked on the independent Linux runtime.
The new carrier SHA is
`e3dce1f26af3e846f06c80dd0c1015a6cc20e39ceec7f63042f3bf0c3cf8347c`;
this is a new acquisition receipt, not a historical predeclared container hash.
Whole selected test members and gzip CRC were checked. INViT and TSPLIB complete
archives and the exact 812-byte TSPLIB reference serialization also passed.
The unchanged frozen preparer reconstructed the same 1,194-instance data SHA:
`7fd3712e365c03d504e342d4139bf94780d97d20aa55652dbe54ec9eb66b6e32`.
The two complete author training members, totaling 8,940,674,847 extracted
bytes, subsequently passed their historical hashes and gzip CRC. From those
fresh bytes, the historical normalizer recreated all 4,992 original non-final
inputs with the identical `43be012d...` SHA recorded in the receipt. No labels
were regenerated and no training was performed by this input check.

The original server's Google connection timeout and first upload failure were
retained. Upload v2 uses `put` for a new destination and `reput` only for an
existing partial. This repaired acquisition infrastructure; it changed no
scientific method or evaluator. Local and remote receipts name their scope.

The independent Ubuntu userspace was installed from the signed official
2023-11-20 snapshot. Full single-suite Jammy debootstrap completed, followed by
normal chroot apt using Jammy updates/security and the 12 pinned toolchain
packages. Both dpkg audits were clean; all 13 toolchain file hashes and the
resulting LKH binary matched the original freeze. Host package metadata for
14 tracked files remained unchanged. Total v2 command wall was 659.613 seconds,
including a 71.934-second public-source build step. These times overlap and
must not be added together. The userspace shares its host kernel.

The earlier multisuite debootstrap v1 failed and remains separate. Its
predependency version mismatch led to an empty `dpkg --install` call; v2 first
completed the base suite before apt resolved updates. No official installation
script or frozen binary hash was relaxed.

`manifest.json` hashes every published receipt and archived payload. The proofs
include commands, signed release metadata, package inventory, full installation
logs and build receipts. Third-party source, compiled objects/binary, the full
rootfs and raw source datasets are excluded from these public proof archives.
These are acquisition/toolchain checks; final scientific acceptance still
requires the primary and supplemental audits.
