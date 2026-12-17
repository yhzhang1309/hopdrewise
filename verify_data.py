"""Check the published H-OPD Parquet files and decode a sample from each."""

import hashlib
import io
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

DATA = Path(__file__).resolve().parent / "data" / "H-OPD"
SHA256 = {
    "mathverse_200_test.parquet": "c2db5816e59078b35788b52d3760e3ba3729e368384b2ad0334c2b9437f8fe91",
    "mathvision_test.parquet": "9f9a86d46329fa554f0a164e99e316cb435171f5db5e28b405dace6d52e433ba",
    "mathvista_200_test.parquet": "9c11bb33b0d1ba12d70cfaf730fb7491b204724e83b77d7ca2b9ba4db586cd78",
    "mmfine_reason_sampled_55k_text_prompt.parquet": "0b42962bc16f9928da32137d5f6a71b9f56949f8dbde98361d9aac49c25f2b06",
}


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path}")
    with pq.ParquetFile(path) as parquet:
        row = next(parquet.iter_batches(batch_size=1)).to_pylist()[0]
        if not row["prompt"]:
            raise ValueError(f"Empty prompt in {path}")
        with Image.open(io.BytesIO(row["images"][0]["bytes"])) as image:
            image.load()
            print(path.name, parquet.metadata.num_rows, "rows", image.size, list(row))


if __name__ == "__main__":
    for name, digest in SHA256.items():
        verify(DATA / name, digest)
