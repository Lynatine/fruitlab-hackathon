#!/usr/bin/env python3
"""Install and verify the five weights of the frozen FruitLab release."""

import argparse
from hashlib import file_digest
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
TAG = "hackathon-v1"
ASSET = "fruitlab-release-weights.tar.gz"
ARCHIVE_SHA256 = "0aaecc43f9cde9962933ceea50c10f391aa21d2fb3bf0b28eb121847c74660ab"
WEIGHTS_SHA256 = {
    "ViT-B-32.pt": "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af",
    "deeplab-hands.safetensors": "934d84eb92bf7d8b3cb9524995d39f9948263a86be43b858bd337ddbf5c2b1fe",
    "rf-detr-nano-clean.pth": "6627382f779f9a837e51de55453affb36c16949c86733a96ad623ca6eaf1cf34",
    "rf-detr-small-mixed.pth": "d6a87aa620067b64c2e94a01367712233697bcfa35d763871f9607f2b0ebe055",
    "rf-detr-nano-ordinary.pth": "e19054636517528111dbd2acf827f5c4d42327b43c0e2b2e9de3e9575c779d89",
}


def verify(path, expected):
    with path.open("rb") as stream:
        actual = file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"{path.name}: SHA-256 {actual}, ожидалось {expected}.")


def github_repository():
    remote = subprocess.run(
        ["git", "-C", str(ROOT), "config", "--get", "remote.origin.url"],
        text=True, capture_output=True, check=False,
    )
    match = re.fullmatch(r"(?:git@github\.com:|(?:ssh://git@|https?://)github\.com/)"
                         r"([\w.-]+/[\w.-]+?)(?:\.git)?/?", remote.stdout.strip())
    if not match:
        raise ValueError("Укажите URL файла GitHub Release или путь к скачанному архиву.")
    return match[1]


def download(url, destination):
    print(f"Загрузка {ASSET}…", flush=True)
    with urlopen(url, timeout=60) as source, destination.open("wb") as target:
        shutil.copyfileobj(source, target, 1024 * 1024)


def acquire(source, scratch):
    if source and not source.startswith(("https://", "http://")):
        return Path(source).expanduser().resolve()
    archive = scratch / ASSET
    if source:
        download(source, archive)
        return archive
    repo = github_repository()
    if shutil.which("gh"):
        print(f"Загрузка {ASSET} из {repo}…", flush=True)
        call = subprocess.run(["gh", "release", "download", TAG, "--repo", repo, "--pattern", ASSET,
                               "--output", str(archive)], check=False)
        if call.returncode == 0:
            return archive
    download(f"https://github.com/{repo}/releases/download/{TAG}/{ASSET}", archive)
    return archive


def install(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="fruitlab-weights-", dir=destination.parent) as temp:
        scratch = Path(temp)
        archive = acquire(source, scratch)
        verify(archive, ARCHIVE_SHA256)
        with tarfile.open(archive, "r:gz") as bundle:
            files = set()
            for entry in bundle:
                if not entry.isfile() or entry.name not in WEIGHTS_SHA256 or entry.name in files:
                    raise ValueError(f"Неожиданный файл в архиве: {entry.name}.")
                target = scratch / entry.name
                with bundle.extractfile(entry) as source_file, target.open("wb") as output_file:
                    shutil.copyfileobj(source_file, output_file, 1024 * 1024)
                verify(target, WEIGHTS_SHA256[entry.name])
                files.add(entry.name)
        if files != set(WEIGHTS_SHA256):
            raise ValueError("В архиве отсутствуют обязательные файлы весов.")
        destination.mkdir(parents=True, exist_ok=True)
        for name in WEIGHTS_SHA256:
            os.replace(scratch / name, destination / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", help="URL GitHub Release или путь к скачанному архиву")
    parser.add_argument("--dest", type=Path, default=ROOT / ".fruitlab/pretrained/v6")
    parser.add_argument("--check", action="store_true", help="Только проверить установленные веса")
    args = parser.parse_args()
    try:
        if args.check:
            for name, digest in WEIGHTS_SHA256.items():
                verify(args.dest / name, digest)
        else:
            install(args.source, args.dest)
    except (OSError, ValueError, tarfile.TarError) as error:
        parser.exit(1, f"Установка весов: {error}\n"
                       "Для закрытого репозитория скачайте архив после входа в GitHub "
                       "и передайте локальный путь установщику.\n")
    print(f"Проверены пять файлов весов в {args.dest}.")


if __name__ == "__main__":
    main()
