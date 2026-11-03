#!/usr/bin/env bash
# Fetch the MuJoCo Menagerie FR3 model (Apache-2.0) into mujoco_push/assets/franka_fr3 (git-ignored, 57 MB).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
dst="$here/assets/franka_fr3"
[ -f "$dst/fr3.xml" ] && { echo "already present: $dst"; exit 0; }
tmp="$(mktemp -d)"
git clone -q --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git "$tmp/m"
git -C "$tmp/m" sparse-checkout set franka_fr3
mkdir -p "$here/assets"
cp -r "$tmp/m/franka_fr3" "$dst"
git -C "$tmp/m" log -1 --format="%H %cs" > "$dst/MENAGERIE_COMMIT"
rm -rf "$tmp"
echo "fetched FR3 model to $dst"
