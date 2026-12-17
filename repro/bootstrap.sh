#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
uv_bin=${UV_BIN:-../.uv}
if [[ ! -x "$uv_bin" ]]; then uv_bin=uv; fi
checkout() {
    local name=$1 repo=$2 revision=$3
    if [[ ! -d "$name/.git" ]]; then
        git clone --no-checkout "https://github.com/rishuray123/$repo.git" "$name"
        git -C "$name" checkout --detach "$revision"
    fi
    [[ $(git -C "$name" rev-parse HEAD) == "$revision" ]]
}
checkout harness H-OPD 540452aed4040772b7d9e0103f27ae122b062e58
checkout verl verl 7796dd9a170095aa75d760ac467bf7b2343b8c45
mkdir -p work/data models
[[ -e harness/verl ]] || ln -s ../verl harness/verl
for f in "$PWD"/../data/H-OPD/*.parquet; do
    [[ -f "$f" ]] || exit 1
    [[ -e "work/data/$(basename "$f")" ]] || ln -s "$f" work/data/
done
[[ -x .venv/bin/python ]] || "$uv_bin" venv --python 3.12 --seed .venv
source .venv/bin/activate
python adapt.py
"$uv_bin" pip install -c environment.lock -r requirements.txt
if ! command -v gcc && ! command -v clang; then
    "$uv_bin" pip install --target .venv/compiler ziglang==0.14.1
    cat > .venv/bin/clang <<'CC'
#!/bin/sh
export ZIG_GLOBAL_CACHE_DIR="$(dirname "$0")/../compiler/cache"
exec "$(dirname "$0")/../compiler/ziglang/zig" cc -target x86_64-linux-gnu "$@"
CC
    chmod +x .venv/bin/clang
fi
python models.py
