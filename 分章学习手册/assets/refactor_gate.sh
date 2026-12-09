#!/usr/bin/env bash
# 一键门禁：任何一步失败都返回非 0。
# 用法：bash assets/refactor_gate.sh
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

fail=0

run() {
  echo ""
  echo "== $* =="
  "$@"
  code=$?
  if [ $code -ne 0 ]; then
    fail=1
  fi
}

run python3 assets/rebuild_combined.py --check
run python3 assets/audit_v13.py
run python3 assets/doclint.py
run python3 assets/doclint.py --all
run python3 assets/consistency.py
run python3 assets/snapshot.py --check

for f in assets/verify_*.py; do
  out=$(python3 "$f" 2>&1)
  code=$?
  echo ""
  echo "== $f =="
  if [ $code -eq 0 ]; then
    echo "$out" | tail -n 1
  else
    echo "$out" | tail -n 25
    fail=1
  fi
done

echo ""
echo "========================================"
if [ $fail -eq 0 ]; then
  echo "[PASS] 全部门禁通过"
else
  echo "[FAIL] 有门禁未通过，见上方输出"
fi
exit $fail
