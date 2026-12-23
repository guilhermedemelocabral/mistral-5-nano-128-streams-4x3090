#!/usr/bin/env bash
# Installs Mistral's NemoChonk vLLM fork at the pinned commit with the three patches of this repository.
#   NEMO_HOME=~/nemochonk-128 ./scripts/install.sh
# Needs git, uv, an NVIDIA driver, g++ and nvcc (CUDA 13.x) on PATH: the exchange and the small-batch kernels are compiled on
# first use. NEMO_HOME must be on a Linux filesystem (not NTFS). Running it again resumes: it never patches twice, and it stops
# if the source tree was changed by something else. Adapted from the install script of
# tonyd2wild/Mistral5-NemoChonk-Nano-4x-RTX3090 (Apache-2.0).
set -euo pipefail
NEMO_HOME=${NEMO_HOME:-$HOME/nemochonk-128}; UV=${UV:-uv}
FORK_URL=${FORK_URL:-https://github.com/mistral/Mistral5-NemoChonk-Preview.git}
FORK_COMMIT=16916ca8d880553d3fa46e40715654c1b6d2f2c3          # the commit the patches are made against
PRECOMPILED_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2   # wheel with the compiled extensions
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
for c in git "$UV" g++ nvcc; do command -v "$c" >/dev/null || { echo "$c not found on PATH"; exit 1; }; done
mkdir -p "$NEMO_HOME"; cd "$NEMO_HOME"
want=$(cat "$REPO"/patches/0*.diff | sha256sum | cut -d' ' -f1); mark=$NEMO_HOME/patches.sha256   # written only after the last patch
if [ -f "$mark" ] && [ "$(cat "$mark")" = "$want" ] && [ "$(git -C src rev-parse HEAD)" = "$FORK_COMMIT" ]; then
  echo "patches already applied"
else
  [ -d src/.git ] || git clone "$FORK_URL" src
  if [ -n "$(git -C src status --porcelain)" ]; then
    echo "$NEMO_HOME/src has changes this script did not finish making (another recipe, other patches, or an interrupted run)."
    echo "Nothing was touched. Move that folder away or choose another NEMO_HOME, then run this again."; exit 1
  fi
  git -C src cat-file -e "$FORK_COMMIT^{commit}" 2>/dev/null || git -C src fetch -q origin "$FORK_COMMIT"
  git -C src checkout -q "$FORK_COMMIT"
  for p in "$REPO"/patches/0*.diff; do git -C src apply "$p"; echo "applied $(basename "$p")"; done
  echo "$want" > "$mark"
fi
[ -d venv ] || "$UV" venv --python 3.12 venv
# shellcheck disable=SC1091
source venv/bin/activate
"$UV" pip install "setuptools>=78.1.1,<81.0.0" "setuptools-rust>=1.9.0,<1.14" "setuptools-scm>=8" \
  wheel cmake ninja jinja2 "packaging>=24.2" regex build torch==2.14.0
(cd src && VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_COMMIT="$PRECOMPILED_COMMIT" "$UV" pip install -e . --no-build-isolation)
echo "done: $NEMO_HOME"
