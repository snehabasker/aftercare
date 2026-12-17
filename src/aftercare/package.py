"""Build the deployable artifacts for deploy/aws (Terraform reads them from build/).

* build/router.tar.gz - SageMaker model archive: model.json (router weights) + code/inference.py
* build/lambda.zip    - Lambda bundle: the aftercare package, its Linux wheels, the corpus and
                        the Titan passage vectors (so a cold start embeds nothing but the query)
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
LAMBDA_DEPS = ["numpy>=1.26,<3", "snowballstemmer>=2.2", "anthropic[bedrock]>=1.17,<2"]


def package_router(router_json: Path, out: Path) -> Path:
    d = json.loads(router_json.read_text(encoding="utf-8"))
    if not d.get("embedder", "").startswith("titan"):
        raise ValueError(f"the deployed router must be trained on Titan embeddings, "
                         f"not {d.get('embedder')!r} (aftercare train-router --embedder titan)")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out, "w:gz") as tar:
        tar.add(router_json, arcname="model.json")
        tar.add(REPO / "deploy" / "sagemaker" / "inference.py", arcname="code/inference.py")
    return out


def package_lambda(corpus: Path, emb_dir: Path, embedder_name: str, out: Path,
                   install: bool = True) -> Path:
    vectors = sorted(emb_dir.glob(f"{embedder_name}_*.npy"))
    langs = {p.name.split("_")[1] for p in vectors}
    if len(langs) < 5:
        raise ValueError(f"need {embedder_name} passage vectors for all 5 languages in {emb_dir}, "
                         f"found {sorted(langs)}; run eval-retrieval --embedder titan first")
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
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--target", str(stage),
                        "--platform", "manylinux2014_x86_64", "--implementation", "cp",
                        "--python-version", "3.12", "--only-binary=:all:", *LAMBDA_DEPS],
                       check=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(stage.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts:
                z.write(f, f.relative_to(stage).as_posix())
    return out
