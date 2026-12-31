#!/usr/bin/env bash
set -euo pipefail

# Double-blind submission & hygiene audit for paper/ and paper/papers/.
# Default: audits all .tex/.bib files for local paths, usernames, internal .docx/Drive links,
#          and verifies every companion paper provides the \ifanonymous double-blind toggle.
# Optional: --build-blind compiles Papers 1-2 under \anonymoustrue into /tmp/ and confirms
#          zero author/email/GitHub leaks in rendered blind submission sources & PDF metadata.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PAPER_DIR="${ROOT_DIR}/paper"
BUILD_BLIND=0
if [ "${1:-}" = "--build-blind" ]; then
  BUILD_BLIND=1
fi

if [ ! -d "$PAPER_DIR" ]; then
  echo "[FAIL] Missing paper directory: $PAPER_DIR" >&2
  exit 1
fi

FAIL=0
CURRENT_USER="$(id -un 2>/dev/null || true)"

# 1. Scan all .tex and .bib files for local filesystem paths, OS username, Google Docs/Drive, or .docx leaks
TARGETS=()
while IFS= read -r -d '' f; do
  TARGETS+=("$f")
done < <(find "$PAPER_DIR" -type f \( -name '*.tex' -o -name '*.bib' \) -print0)

FORBIDDEN_REGEX='(/Users/|/home/|drive\.google\.com|docs\.google\.com|\.docx)'
if [ -n "$CURRENT_USER" ]; then
  FORBIDDEN_REGEX="(/Users/|/home/|drive\\.google\\.com|docs\\.google\\.com|\\.docx|/${CURRENT_USER}/)"
fi

for f in "${TARGETS[@]}"; do
  if grep -En "$FORBIDDEN_REGEX" "$f" >/dev/null 2>&1; then
    echo "[FAIL] Potential path/internal-doc leak in $f:" >&2
    grep -En "$FORBIDDEN_REGEX" "$f" >&2
    FAIL=1
  fi
done

# 2. Verify both standalone flagship companion papers (standard + elsarticle) support \ifanonymous
for stem in paper1_pde_greeks paper2_spx_calibration_hedging; do
  for suffix in "" "_elsarticle"; do
    tex="${PAPER_DIR}/papers/${stem}${suffix}.tex"
    if [ ! -f "$tex" ]; then
      echo "[FAIL] Missing companion manuscript: $tex" >&2
      FAIL=1
      continue
    fi
    if ! grep -q '\\newif\\ifanonymous' "$tex"; then
      echo "[FAIL] Missing \\newif\\ifanonymous toggle in $tex" >&2
      FAIL=1
    fi
    if ! grep -q '\\ifanonymous' "$tex"; then
      echo "[FAIL] Missing \\ifanonymous conditional block in $tex" >&2
      FAIL=1
    fi
  done
done

# 3. Check compiled PDF metadata (if pdfinfo is installed) for local host/user paths
if command -v pdfinfo >/dev/null 2>&1; then
  PDF_REGEX='(/Users/|/home/)'
  if [ -n "$CURRENT_USER" ]; then
    PDF_REGEX="(/Users/|/home/|${CURRENT_USER})"
  fi
  while IFS= read -r -d '' pdf; do
    if pdfinfo "$pdf" | grep -Ei 'Author:|Creator:|Title:' | grep -Ei "$PDF_REGEX" >/dev/null 2>&1; then
      echo "[FAIL] Potential host/user metadata leak in $pdf" >&2
      FAIL=1
    fi
  done < <(find "$PAPER_DIR" -type f -name '*.pdf' -print0)
fi

# 4. Optional --build-blind check: flip \anonymousfalse -> \anonymoustrue in /tmp/ and compile
if [ "$BUILD_BLIND" -eq 1 ]; then
  TMP_BLIND="/tmp/cvpinn_blind_audit"
  rm -rf "$TMP_BLIND"
  mkdir -p "$TMP_BLIND"
  cp -R "${PAPER_DIR}/papers/." "$TMP_BLIND/"
  for stem in paper1_pde_greeks paper2_spx_calibration_hedging; do
    tex="${TMP_BLIND}/${stem}.tex"
    sed -i.bak 's/\\anonymousfalse/\\anonymoustrue/g' "$tex"
    rm -f "${tex}.bak"
    if command -v tectonic >/dev/null 2>&1; then
      (cd "$TMP_BLIND" && tectonic --only-cached "${stem}.tex" >/dev/null 2>&1) || tectonic -X compile "$tex" >/dev/null 2>&1
    fi
    # Confirm compiled blind PDF does not contain author email or GitHub handle in uncompressed stream check
    python3 - "$TMP_BLIND/${stem}.pdf" <<'PY'
import sys, zlib, re
raw = open(sys.argv[1], "rb").read()
chunks = [raw]
for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.S):
    try:
        chunks.append(zlib.decompress(m.group(1)))
    except Exception:
        pass
blob = b"\n".join(chunks).lower()
for bad in (b"dolong2110", b"long chau do", b"chau tuan do", b"gmail.com", b"google", b"texas at austin", b"dauphine"):
    if bad in blob:
        print(f"[FAIL] Blind PDF {sys.argv[1]} leaked token: {bad!r}", file=sys.stderr)
        sys.exit(1)
print(f"[PASS] Blind PDF verified leak-free: {sys.argv[1]}")
PY
  done
  rm -rf "$TMP_BLIND"
fi

if [ "$FAIL" -ne 0 ]; then
  exit 1
fi

echo "[PASS] Double-blind & hygiene audit PASSED for paper/ and paper/papers/"
