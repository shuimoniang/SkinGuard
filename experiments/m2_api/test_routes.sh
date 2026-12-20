set -euo pipefail
cd "$(dirname "$0")/.."
source activate.sh
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
sed -e '/^seen=set()/,/^assert len(seen)/c\records=[dict(id=r["id"],role=r["role"],fold=r["fold"],zM2=np.sin(r["id"])) for r in rows]' -e "s|RUN=Path(.*|RUN=Path('$tmp')|" m2_api/build.py >"$tmp/build.py"
sed "s|RUN=Path(.*|RUN=Path('$tmp')|" m2_api/check.py >"$tmp/check.py"
PYTHONPATH="$PYTHONPATH:m2_api" python "$tmp/build.py" >/dev/null
python "$tmp/check.py"
