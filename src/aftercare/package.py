"""Build the deployable artifacts for deploy/aws (Terraform reads them from build/).

* build/router.tar.gz - SageMaker model archive: e5/ (multilingual-e5-base weights + tokenizer),
                        router.json (router head) and code/inference.py
* build/lambda.zip    - Lambda bundle: the aftercare package, its Linux wheels, the corpus and
                        the e5 passage vectors (so a cold start embeds nothing but the query)
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# what the Lambda imports at runtime (lxml / scikit-learn / torch are build-time only)
# (boto3/botocore come with the Lambda Python runtime)
LAMBDA_DEPS = ["numpy>=1.26,<3", "snowballstemmer>=2.2", "httpx>=0.27"]
E5_MODEL = "intfloat/multilingual-e5-base"
E5_FILES = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
            "special_tokens_map.json", "sentencepiece.bpe.model"]


def package_router(router_json: Path, out: Path, e5_dir: Path | None = None) -> Path:
    d = json.loads(router_json.read_text(encoding="utf-8"))
    if d.get("embedder") != "multilingual-e5-base":
        raise ValueError(f"the endpoint serves multilingual-e5-base; {router_json} was trained "
                         f"on {d.get('embedder')!r}")
    if e5_dir is None:
        from huggingface_hub import snapshot_download

        e5_dir = Path(snapshot_download(E5_MODEL, allow_patterns=E5_FILES))
    missing = [f for f in E5_FILES if not (e5_dir / f).exists()]
    if missing:
        raise FileNotFoundError(f"{e5_dir} lacks {missing}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out, "w:gz") as tar:
        for f in E5_FILES:
            tar.add(e5_dir / f, arcname=f"e5/{f}")
        tar.add(router_json, arcname="router.json")
        tar.add(REPO / "deploy" / "sagemaker" / "inference.py", arcname="code/inference.py")
    return out


def linux_wheels_cmd(target: Path, has_pip: bool | None = None,
                     uv: str | None = None) -> list[str]:
    """Install the Lambda's Linux wheels with pip, or uv when the venv has no pip (uv venvs)."""
    if has_pip is None:
        import importlib.util

        has_pip = importlib.util.find_spec("pip") is not None
    if has_pip:
        return [sys.executable, "-m", "pip", "install", "--quiet", "--target", str(target),
                "--platform", "manylinux2014_x86_64", "--implementation", "cp",
                "--python-version", "3.12", "--only-binary=:all:", *LAMBDA_DEPS]
    uv = uv or shutil.which("uv")
    if not uv:
        raise RuntimeError("need pip or uv to install the Lambda's Linux wheels")
    return [uv, "pip", "install", "--quiet", "--target", str(target),
            "--python-platform", "x86_64-manylinux2014", "--python-version", "3.12",
            "--only-binary", ":all:", *LAMBDA_DEPS]


def package_lambda(corpus: Path, emb_dir: Path, embedder_name: str, out: Path,
                   install: bool = True) -> Path:
    vectors = sorted(emb_dir.glob(f"{embedder_name}_*.npy"))
    langs = {p.name.split("_")[1] for p in vectors}
    if len(langs) < 5:
        raise ValueError(f"need {embedder_name} passage vectors for all 5 languages in {emb_dir}, "
                         f"found {sorted(langs)}; run eval-retrieval --embedder e5 first")
    stage = out.parent / "lambda"
    shutil.rmtree(stage, ignore_errors=True)
    pkg = stage / "aftercare"
    shutil.copytree(REPO / "src" / "aftercare", pkg,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "bundle"))
    bundle = pkg / "bundle"
    (bundle / "emb").mkdir(parents=True)
    shutil.copy2(corpus, bundle / "corpus.jsonl")
    for p in vectors:
        shutil.copy2(p, bundle / "emb" / p.name)
    if install:
        subprocess.run(linux_wheels_cmd(stage), check=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(stage.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts:
                z.write(f, f.relative_to(stage).as_posix())
    return out
