import concurrent.futures as cf
import hashlib
import json
import pathlib
import subprocess

base = pathlib.Path(__file__).resolve().parent / "models"


def fetch(task):
    name, sha, f = task
    file = f["rfilename"]
    dest = base / name / file
    if dest.is_file() and dest.stat().st_size == f["size"]:
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    subprocess.run(
        [
            "curl",
            "--retry",
            "6",
            "--retry-all-errors",
            "-fsSL",
            "-C",
            "-",
            f"https://huggingface.co/Qwen/{name}/resolve/{sha}/{file}",
            "-o",
            str(tmp),
        ],
        check=True,
    )
    assert tmp.stat().st_size == f["size"]
    if "lfs" in f:
        with tmp.open("rb") as s:
            assert hashlib.file_digest(s, "sha256").hexdigest() == f["lfs"]["sha256"]
    tmp.replace(dest)
    print(dest, flush=True)


tasks = []
for name, revision in {
    "Qwen3-VL-2B-Instruct": "89644892e4d85e24eaac8bacfd4f463576704203",
    "Qwen3-VL-4B-Instruct": "ebb281ec70b05090aa6165b016eac8ec08e71b17",
    "Qwen3-4B-Instruct-2507": "cdbee75f17c01a7cc42f958dc650907174af0554",
}.items():
    (base / name).mkdir(parents=True, exist_ok=True)
    info = json.loads(
        subprocess.check_output(
            [
                "curl",
                "-fsSL",
                "--retry",
                "4",
                "https://huggingface.co/api/models/Qwen/"
                + name
                + "/revision/"
                + revision
                + "?blobs=true",
            ]
        )
    )
    print(name, info["sha"], flush=True)
    tasks.extend(
        (name, info["sha"], f)
        for f in info["siblings"]
        if "/" not in f["rfilename"]
        and f["rfilename"].endswith((".json", ".safetensors", ".txt", ".jinja"))
    )
with cf.ThreadPoolExecutor(10) as pool:
    list(pool.map(fetch, tasks))
