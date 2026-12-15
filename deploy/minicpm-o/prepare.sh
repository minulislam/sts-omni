#!/usr/bin/env bash
set -euo pipefail

revision="47709a9210dfd71afa76c058e017fc8c4db5c8d2"
directory="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source_dir="${directory}/source"

if [[ -d "${source_dir}/.git" ]]; then
  current="$(git -C "${source_dir}" rev-parse HEAD)"
  if [[ "${current}" != "${revision}" ]]; then
    echo "MiniCPM-o source at ${source_dir} is ${current}, expected ${revision}." >&2
    echo "Move or update that checkout explicitly; this script will not overwrite it." >&2
    exit 1
  fi
  if [[ -n "$(git -C "${source_dir}" status --short)" ]]; then
    echo "MiniCPM-o source at ${source_dir} has local changes; preserve or remove them explicitly." >&2
    exit 1
  fi
  echo "MiniCPM-o source already pinned at ${revision}."
  exit 0
fi

if [[ -e "${source_dir}" ]]; then
  echo "${source_dir} exists but is not a git checkout; move it aside explicitly." >&2
  exit 1
fi

git clone --filter=blob:none --no-checkout https://github.com/OpenBMB/MiniCPM-o-Demo.git "${source_dir}"
git -C "${source_dir}" fetch --depth 1 origin "${revision}"
git -C "${source_dir}" checkout --detach "${revision}"
echo "MiniCPM-o source pinned at ${revision}."
