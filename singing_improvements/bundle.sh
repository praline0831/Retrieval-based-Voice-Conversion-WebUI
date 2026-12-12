#!/usr/bin/env bash
# Snapshot/overlay bundle for the singing-improvement work in this conversation.
# Only Python and shell scripts are included; no audio, weights, logs, indexes,
# features, datasets, or evaluation outputs are part of this bundle.
#
# Usage:
#   ./bundle.sh          # show what would be applied
#   ./bundle.sh --apply  # copy scripts to their original RVC-relative paths
set -euo pipefail

BUNDLE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$BUNDLE/.." && pwd)
MODE=${1:---check}

case "$MODE" in
  --check|"") ACTION=check ;;
  --apply) ACTION=apply ;;
  *) echo "usage: $0 [--check|--apply]" >&2; exit 2 ;;
esac

mapfile -d '' files < <(find "$BUNDLE" -type f \( -name '*.py' -o -name '*.sh' \) ! -name 'bundle.sh' -print0 | sort -z)

for src in "${files[@]}"; do
  rel=${src#"$BUNDLE"/}
  dst="$ROOT/$rel"
  if [ "$ACTION" = apply ]; then
    mkdir -p "$(dirname "$dst")"
    if [[ "$rel" == *.sh ]]; then
      install -m 0755 "$src" "$dst"
    else
      install -m 0644 "$src" "$dst"
    fi
    echo "applied $rel"
  else
    echo "$rel"
  fi
done

echo "${#files[@]} script files ($ACTION)"
