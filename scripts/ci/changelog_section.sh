#!/usr/bin/env bash
set -euo pipefail

VERSION="${1:?usage: changelog_section.sh <X.Y.Z>}"
CHANGELOG="${2:-CHANGELOG.md}"

if [[ ! -f "$CHANGELOG" ]]; then
  echo "::error::$CHANGELOG not found" >&2
  exit 1
fi

SECTION=$(awk -v ver="$VERSION" '
  $0 ~ "^## \\[" ver "\\]" { found=1; next }
  found && /^## \[/ { exit }
  found { print }
' "$CHANGELOG")

if [[ -z "${SECTION//[[:space:]]/}" ]]; then
  echo "::error::No changelog section found for version $VERSION in $CHANGELOG (expected heading: ## [$VERSION])" >&2
  exit 1
fi

printf '%s\n' "$SECTION"
