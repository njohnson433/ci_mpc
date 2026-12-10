#!/bin/bash
# Build the PINNED BLASFEO + HPIPM shared libraries with ONE fixed target (no CPU auto-detection) and write
# ci_mpc_planner/ci_mpc_planner/c3plus/hpipm_dist/<name>.tar.gz + MANIFEST (sha256 of the tarball and of both libraries). The committed tarball is what every machine
# loads (c3plus/hpipm_lib.py verifies the hashes), so local runs, Euler nodes and containers execute identical binaries.
# Rebuild only to change versions / flags (then commit the new tarball + MANIFEST together, and re-run the bit-identity check).
#
#   third_party/hpipm/build.sh            (needs git, make, gcc; ~1 min)
#
# Target: BLASFEO X64_INTEL_HASWELL (-m64 -mavx2 -mfma, LA=HIGH_PERFORMANCE), HPIPM AVX (-mavx), both -O2.
# AVX2 + FMA: every Euler CPU node (AMD EPYC 7742 / 7H12 / 7763 / 9654), the GPU nodes' hosts and the i9-13900K.
# The AVX-512 build variants are deliberately NOT used (the i9-13900K has no AVX-512; one binary must run everywhere).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
DIST="$HERE/../../ci_mpc_planner/ci_mpc_planner/c3plus/hpipm_dist"     # shipped INSIDE the package (Euler payload, colcon install)
mkdir -p "$DIST"
BLASFEO_COMMIT=1fe2654d7a1c645b8c0bca4c20c4cc32267c2212     # github.com/giaf/blasfeo, 2026-11-26
HPIPM_COMMIT=802bbac257037ca890f42107b24de12ba3b21808       # github.com/giaf/hpipm, 2026-11-26
NAME=hpipm-802bbac-blasfeo-1fe2654-x64haswell
WORK=$(mktemp -d "${TMPDIR:-/tmp}/hpipm_build.XXXXXX")
trap 'rm -rf "$WORK"' EXIT
cd "$WORK"
git clone -q https://github.com/giaf/blasfeo.git && git -C blasfeo checkout -q $BLASFEO_COMMIT
git clone -q https://github.com/giaf/hpipm.git && git -C hpipm checkout -q $HPIPM_COMMIT
make -s -C blasfeo -j8 shared_library TARGET=X64_INTEL_HASWELL LA=HIGH_PERFORMANCE CC=gcc > blasfeo.log 2>&1
# libhpipm.so needs libblasfeo.so (no SONAME): rpath $ORIGIN so it is found next to it without LD_LIBRARY_PATH.
# -Wl options only reach the link step (compile steps use -c), so the object code is unchanged.
make -s -C hpipm -j8 shared_library TARGET=AVX BLASFEO_PATH="$WORK/blasfeo" CC="gcc -Wl,-rpath,'\$\$ORIGIN'" > hpipm.log 2>&1
readelf -d hpipm/lib/libhpipm.so | grep -q 'R.*PATH.*\$ORIGIN' || { echo "rpath \$ORIGIN missing"; exit 1; }
mkdir -p pkg/$NAME/lib
cp blasfeo/lib/libblasfeo.so hpipm/lib/libhpipm.so pkg/$NAME/lib/
cp blasfeo/LICENSE.txt pkg/$NAME/LICENSE.blasfeo.txt 2>/dev/null || cp blasfeo/LICENSE* pkg/$NAME/ 2>/dev/null || true
cp hpipm/LICENSE.txt pkg/$NAME/LICENSE.hpipm.txt 2>/dev/null || cp hpipm/LICENSE* pkg/$NAME/ 2>/dev/null || true
{ echo "blasfeo $BLASFEO_COMMIT TARGET=X64_INTEL_HASWELL LA=HIGH_PERFORMANCE"; echo "hpipm $HPIPM_COMMIT TARGET=AVX";
  gcc --version | sed -n 1p; ldd --version | sed -n 1p; uname -m; } > pkg/$NAME/BUILDINFO
# deterministic tarball (sorted, fixed mtime / owner, gzip without timestamp)
tar --sort=name --mtime='2026-12-10 00:00:00' --owner=0 --group=0 --numeric-owner -C pkg -cf - $NAME | gzip -n -9 > "$DIST/$NAME.tar.gz"
{ echo "# pinned HPIPM / BLASFEO binaries (third_party/hpipm/build.sh); c3plus/hpipm_lib.py refuses other bytes"
  echo "tarball = $NAME.tar.gz"
  echo "tarball_sha256 = $(sha256sum "$DIST/$NAME.tar.gz" | cut -d' ' -f1)"
  echo "libblasfeo.so = $(sha256sum pkg/$NAME/lib/libblasfeo.so | cut -d' ' -f1)"
  echo "libhpipm.so = $(sha256sum pkg/$NAME/lib/libhpipm.so | cut -d' ' -f1)"
  sed 's/^/# /' pkg/$NAME/BUILDINFO; } > "$DIST/MANIFEST"
cat "$DIST/MANIFEST"
