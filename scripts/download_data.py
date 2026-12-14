#!/usr/bin/env python3
"""Download CIFAR-10 and ESC-50, split each into an ingest set and a
held-out query set, and write `query.jpg` / `sample.wav` at the project
root. Safe to re-run: every step is skipped if its output already exists.
"""

import csv
import os
import pickle
import random
import shutil
import sys
import tarfile
import zipfile

import requests
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mmdb.config import DATA_DIR, PROJECT_ROOT

CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
ESC50_URL = "https://github.com/karolpiczak/ESC-50/archive/master.zip"

RAW_DIR = os.path.join(DATA_DIR, "raw")
HOLDOUT_DIR = os.path.join(DATA_DIR, "holdout")
IMAGE_DIR = os.path.join(DATA_DIR, "media", "image")
AUDIO_DIR = os.path.join(DATA_DIR, "media", "audio")
HOLDOUT_IMAGE_DIR = os.path.join(HOLDOUT_DIR, "image")
HOLDOUT_AUDIO_DIR = os.path.join(HOLDOUT_DIR, "audio")

N_IMAGES_TOTAL = 5000
N_IMAGES_HOLDOUT = 120
N_AUDIO_HOLDOUT = 120

SEED = 513


def _download(url: str, dest: str) -> None:
    if os.path.exists(dest):
        return
    print(f"downloading {url}")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    os.rename(tmp, dest)


def _ensure_cifar() -> str:
    archive = os.path.join(RAW_DIR, "cifar-10-python.tar.gz")
    extracted = os.path.join(RAW_DIR, "cifar-10-batches-py")
    if not os.path.isdir(extracted):
        _download(CIFAR_URL, archive)
        print("extracting cifar-10")
        with tarfile.open(archive) as tar:
            tar.extractall(RAW_DIR)
    return extracted


def _ensure_esc50() -> str:
    archive = os.path.join(RAW_DIR, "ESC-50-master.zip")
    extracted = os.path.join(RAW_DIR, "ESC-50-master")
    if not os.path.isdir(extracted):
        _download(ESC50_URL, archive)
        print("extracting ESC-50")
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(RAW_DIR)
    return extracted


def _load_cifar_batch(path: str):
    with open(path, "rb") as f:
        d = pickle.load(f, encoding="bytes")
    data = d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    labels = d[b"labels"]
    return data, labels


def _split_images(cifar_dir: str) -> None:
    if os.path.isdir(IMAGE_DIR) and len(os.listdir(IMAGE_DIR)) >= N_IMAGES_TOTAL - N_IMAGES_HOLDOUT:
        print("images already split, skipping")
        return
    os.makedirs(IMAGE_DIR, exist_ok=True)
    os.makedirs(HOLDOUT_IMAGE_DIR, exist_ok=True)

    with open(os.path.join(cifar_dir, "batches.meta"), "rb") as f:
        meta = pickle.load(f, encoding="bytes")
    label_names = [n.decode("utf-8") for n in meta[b"label_names"]]

    batch_files = ["data_batch_1", "data_batch_2", "data_batch_3", "data_batch_4", "data_batch_5", "test_batch"]
    all_images, all_labels = [], []
    for bf in batch_files:
        data, labels = _load_cifar_batch(os.path.join(cifar_dir, bf))
        all_images.append(data)
        all_labels.extend(labels)
    import numpy as np
    all_images = np.concatenate(all_images, axis=0)

    rng = random.Random(SEED)
    indices = list(range(len(all_images)))
    rng.shuffle(indices)
    indices = indices[:N_IMAGES_TOTAL]

    holdout_set = set(indices[:N_IMAGES_HOLDOUT])
    for n, idx in enumerate(indices):
        label = label_names[all_labels[idx]]
        fname = f"{n:05d}_{label}.png"
        out_dir = HOLDOUT_IMAGE_DIR if idx in holdout_set else IMAGE_DIR
        Image.fromarray(all_images[idx]).save(os.path.join(out_dir, fname))

    print(f"wrote {N_IMAGES_TOTAL - N_IMAGES_HOLDOUT} ingest images, {N_IMAGES_HOLDOUT} held out")


def _split_audio(esc50_dir: str) -> None:
    if os.path.isdir(AUDIO_DIR) and len(os.listdir(AUDIO_DIR)) >= 2000 - N_AUDIO_HOLDOUT:
        print("audio already split, skipping")
        return
    os.makedirs(AUDIO_DIR, exist_ok=True)
    os.makedirs(HOLDOUT_AUDIO_DIR, exist_ok=True)

    meta_path = os.path.join(esc50_dir, "meta", "esc50.csv")
    rows = list(csv.DictReader(open(meta_path)))
    rng = random.Random(SEED)
    rng.shuffle(rows)

    holdout_rows = rows[:N_AUDIO_HOLDOUT]
    ingest_rows = rows[N_AUDIO_HOLDOUT:]

    audio_src_dir = os.path.join(esc50_dir, "audio")
    for row in ingest_rows:
        shutil.copyfile(os.path.join(audio_src_dir, row["filename"]), os.path.join(AUDIO_DIR, row["filename"]))
    for row in holdout_rows:
        shutil.copyfile(os.path.join(audio_src_dir, row["filename"]), os.path.join(HOLDOUT_AUDIO_DIR, row["filename"]))

    print(f"wrote {len(ingest_rows)} ingest audio clips, {len(holdout_rows)} held out")


def _write_sample_query_files() -> None:
    query_jpg = os.path.join(PROJECT_ROOT, "query.jpg")
    if not os.path.exists(query_jpg):
        src = sorted(os.listdir(HOLDOUT_IMAGE_DIR))[0]
        Image.open(os.path.join(HOLDOUT_IMAGE_DIR, src)).convert("RGB").save(query_jpg)
        print(f"wrote {query_jpg} (from held-out {src})")

    sample_wav = os.path.join(PROJECT_ROOT, "sample.wav")
    if not os.path.exists(sample_wav):
        src = sorted(os.listdir(HOLDOUT_AUDIO_DIR))[0]
        shutil.copyfile(os.path.join(HOLDOUT_AUDIO_DIR, src), sample_wav)
        print(f"wrote {sample_wav} (from held-out {src})")


def main() -> None:
    os.makedirs(RAW_DIR, exist_ok=True)
    cifar_dir = _ensure_cifar()
    esc50_dir = _ensure_esc50()
    _split_images(cifar_dir)
    _split_audio(esc50_dir)
    _write_sample_query_files()
    print("done")


if __name__ == "__main__":
    main()
