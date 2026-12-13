# Recreate the recorded LKH toolchain userspace

The [completed isolated installation](../results/source-toolchain-reproduction-v1/README.md)
established all 12 pinned packages and 13 toolchain file hashes before compiling
the original LKH binary. This recipe follows that successful sequence. It
requires Linux amd64, root with chroot/device-node capabilities, an Ubuntu
archive keyring and host `python3`, `curl`, `dpkg-deb`, `gpgv` and `chroot`. Use a new ASCII
workspace, sufficient storage and an allowed CPU. It shares the host kernel.
The ordinary reproduction guide's bootstrap also works if the exact checked
toolchain is already installed. Do not upgrade the host compiler to follow this
recipe; all package installation below is inside the new rootfs.

First obtain the fixed code/assets as described in the reproduction guide.
Run the following in one root Bash session, after setting `CODE_ROOT`,
`ASSET_ROOT` and a fresh `PROVISION_ROOT` outside both checkouts. The command selects the first CPU allowed for the current process.

```bash
set -euo pipefail
PROVISION_ROOT="$PWD/lkh-provision"
CPU=$(python3 -c 'import os; print(min(os.sched_getaffinity(0)))')
test ! -e "$PROVISION_ROOT"
mkdir -p "$PROVISION_ROOT"/{tools,cache,tmp,evidence}
ROOTFS="$PROVISION_ROOT/rootfs"
SNAP=https://snapshot.ubuntu.com/ubuntu/20231120T000000Z/
DEB="$PROVISION_ROOT/cache/debootstrap.deb"
curl --fail --location "${SNAP}pool/main/d/debootstrap/debootstrap_1.0.126+nmu1ubuntu0.5_all.deb" -o "$DEB"
printf '%s  %s\n' 94fde983c53428ee473765187f0750ff4a6370d7312a4d7a5490c4e2425eb246 "$DEB" | sha256sum -c -
dpkg-deb -x "$DEB" "$PROVISION_ROOT/tools"
export DEBOOTSTRAP_DIR="$PROVISION_ROOT/tools/usr/share/debootstrap"
export TMPDIR="$PROVISION_ROOT/tmp"
taskset -c "$CPU" nice -n 19 "$PROVISION_ROOT/tools/usr/sbin/debootstrap" \
  --arch=amd64 --variant=minbase --include=ca-certificates,ubuntu-keyring \
  --components=main --force-check-gpg \
  --keyring=/usr/share/keyrings/ubuntu-archive-keyring.gpg \
  --cache-dir="$PROVISION_ROOT/cache" jammy "$ROOTFS" "$SNAP" \
  > "$PROVISION_ROOT/evidence/debootstrap.log" 2>&1
chroot "$ROOTFS" dpkg --audit > "$PROVISION_ROOT/evidence/base-audit.log"
test ! -s "$PROVISION_ROOT/evidence/base-audit.log"
chroot "$ROOTFS" dpkg-query -W '-f=${Package}\t${Status}\n' apt ca-certificates ubuntu-keyring
```

Require successful full first/second-stage installation and all three essential
packages `install ok installed`. Preserve every nonzero attempt. The original
v1 attempt supplied extra suites during debootstrap and failed in predependency
resolution; the successful v2 first installed only Jammy. Package signatures
remain required. Configure the additional signed suites only after base success:

```bash
printf '#!/bin/sh\nexit 101\n' > "$ROOTFS/usr/sbin/policy-rc.d"
chmod 755 "$ROOTFS/usr/sbin/policy-rc.d"
for SUITE in jammy jammy-updates jammy-security; do
  printf 'deb %s %s main\n' "$SNAP" "$SUITE"
done > "$ROOTFS/etc/apt/sources.list"
cp /etc/resolv.conf "$ROOTFS/etc/resolv.conf"
printf '%s\n' 'Acquire::Check-Valid-Until "false";' 'Acquire::Retries "0";' \
  'Dpkg::Use-Pty "false";' 'APT::Install-Recommends "false";' \
  > "$ROOTFS/etc/apt/apt.conf.d/99-isolated-reproduction"
IN_ROOT=(chroot "$ROOTFS" /usr/bin/env -i PATH=/usr/sbin:/usr/bin:/sbin:/bin \
  HOME=/root TMPDIR=/tmp LANG=C LC_ALL=C DEBIAN_FRONTEND=noninteractive)
"${IN_ROOT[@]}" apt-get update > "$PROVISION_ROOT/evidence/apt-update.log" 2>&1
"${IN_ROOT[@]}" apt-get -y install gcc python3 \
  binutils=2.38-4ubuntu2.3 binutils-x86-64-linux-gnu=2.38-4ubuntu2.3 \
  gcc-11=11.4.0-1ubuntu1~22.04 cpp-11=11.4.0-1ubuntu1~22.04 \
  gcc-11-base=11.4.0-1ubuntu1~22.04 libgcc-11-dev=11.4.0-1ubuntu1~22.04 \
  libc6=2.35-0ubuntu3.4 libc6-dev=2.35-0ubuntu3.4 libc-dev-bin=2.35-0ubuntu3.4 \
  libgcc-s1=12.3.0-1ubuntu1~22.04 linux-libc-dev=5.15.0-88.98 make=4.3-4.1build1 \
  > "$PROVISION_ROOT/evidence/toolchain-install.log" 2>&1
"${IN_ROOT[@]}" dpkg --audit > "$PROVISION_ROOT/evidence/toolchain-audit.log"
test ! -s "$PROVISION_ROOT/evidence/toolchain-audit.log"
"${IN_ROOT[@]}" dpkg-query -W '-f=${Package}\t${Version}\t${db:Status-Abbrev}\n' \
  > "$PROVISION_ROOT/evidence/packages.txt"
mkdir -p "$ROOTFS/code/configs"
cp "$CODE_ROOT/configs/reference_assets.json" "$CODE_ROOT/configs/reference_asset_hashes.json" "$ROOTFS/code/configs/"
cp "$ASSET_ROOT/reproduction/bootstrap_lkh.py" "$ROOTFS/bootstrap_lkh.py"
"${IN_ROOT[@]}" python3 /bootstrap_lkh.py --code /code --root /runtime --cpu "$CPU" \
  > "$PROVISION_ROOT/evidence/bootstrap.log" 2>&1
printf '%s  %s\n' 230a41fe831568aeafd1d6938435038d0eb19591260a154408fad5eea9ddecef \
  "$ROOTFS/runtime/external/lkh3/LKH" | sha256sum -c -
```

The snapshot's historical expiry check is disabled; signature validation is
retained. The unchanged public bootstrap refuses incorrect toolchain bytes,
package versions, pinned source or binary identity. Its result and full recipe
are in `$ROOTFS/runtime/operations/lkh-bootstrap-v1/`. The recorded v2 total
wall time was 659.613 seconds on the same host; download speed, filesystem and
CPU affect a new run. Its host apt/dpkg metadata checks covered 14 files and
passed. This is evidence of a new userspace, with the kernel and hardware shared.

Use the checked toolchain's binary and all helper-installed allowlisted source
files in the normal runtime if desired; the original freeze checks their hashes
again. The chroot directory is not a substitute for the GPU environment.
