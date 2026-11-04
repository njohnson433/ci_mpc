#!/usr/bin/env bash
# Fetch the Factory M16 nut / bolt scene (mujoco_warp benchmarks/franka_threading: Isaac Lab Factory BSD-3 +
# mjfit MIT, see its LICENSE) into mujoco_assembly/assets/franka_threading (git-ignored, 1.7 MB). Data only (MJCF).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
dst="$here/assets/franka_threading"
ref=4911167e3f2deebe5843fab28a01dec733343803   # mujoco_warp main, 2026-11-03
[ -f "$dst/scene.xml" ] && { echo "already present: $dst"; exit 0; }
tmp="$(mktemp -d)"
git clone -q --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_warp.git "$tmp/w"
git -C "$tmp/w" checkout -q "$ref"
git -C "$tmp/w" sparse-checkout set benchmarks/franka_threading
mkdir -p "$dst"
cp "$tmp/w/benchmarks/franka_threading/"{scene.xml,LICENSE,README.md} "$dst/"
echo "$ref" > "$dst/MUJOCO_WARP_COMMIT"
rm -rf "$tmp"
echo "fetched threading scene to $dst"
