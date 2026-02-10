#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AMASS npz -> SMPL-H joints (Jtr) npy 変換スクリプト

- GPU を使う場合は、PyTorch が対象GPUのSMアーキテクチャ(sm_86等)をサポートしている必要があります。
- cuda:N の N が存在しない場合は "invalid device ordinal" になるため、device_count を確認して自動で安全に選びます。

使い方例:
  # 1) AMASS ディレクトリを丸ごと変換
  python raw_pose_processing.py extract_amass \
    --amass_root ./amass_data --out_root ./pose_data \
    --body_models_root ./body_models --device auto

  # 2) index.csv に基づき joints を切り出して保存
  python raw_pose_processing.py build_joints \
    --index_csv ./index.csv --save_dir ./joints --fps 20
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

# human_body_prior
from human_body_prior.tools.omni_tools import copy2cpu as c2c
from human_body_prior.body_model.body_model import BodyModel


def _sm_tag(capability):
    # capability: (major, minor)
    return f"sm_{capability[0]}{capability[1]}"


def pick_device(requested: str = "auto") -> torch.device:
    """
    requested:
      - "auto": CUDAが使えて互換性があれば cuda:0、だめならcpu
      - "cpu": CPU固定
      - "cuda" or "cuda:0" のような指定も可
    """
    if requested is None:
        requested = "auto"
    requested = requested.strip().lower()

    if requested == "cpu":
        return torch.device("cpu")

    if not torch.cuda.is_available():
        return torch.device("cpu")

    # device index の決定
    if requested == "auto" or requested == "cuda":
        idx = 0
    else:
        # "cuda:1" のような形式を想定
        if requested.startswith("cuda:"):
            try:
                idx = int(requested.split(":", 1)[1])
            except Exception:
                idx = 0
        else:
            # それ以外は auto 扱い
            idx = 0

    count = torch.cuda.device_count()
    if count <= 0:
        return torch.device("cpu")
    if idx < 0 or idx >= count:
        print(f"[warn] Requested cuda:{idx} but visible device_count={count}. Fallback to cuda:0.", file=sys.stderr)
        idx = 0

    dev = torch.device(f"cuda:{idx}")

    # PyTorchビルドがそのGPU(SM)を含むかチェック
    try:
        cap = torch.cuda.get_device_capability(dev)
        sm = _sm_tag(cap)
        arch_list = torch.cuda.get_arch_list()  # e.g., ['sm_70', 'sm_75', ...]
        if arch_list and (sm not in arch_list):
            # 互換性がないと警告が出て実行が不安定になるためCPUへ
            print(
                f"[warn] GPU {torch.cuda.get_device_name(dev)} capability {sm} is NOT in this PyTorch arch list: {arch_list}",
                file=sys.stderr,
            )
            print("[warn] Falling back to CPU. Please install a PyTorch build that supports your GPU (e.g., sm_86 for RTX A6000).",
                  file=sys.stderr)
            return torch.device("cpu")
    except Exception as e:
        # 取得できない環境もあるので、その場合はチェックをスキップ
        print(f"[info] Arch compatibility check skipped ({type(e).__name__}: {e})", file=sys.stderr)

    return dev


def load_body_models(body_models_root: Path, device: torch.device, num_betas: int = 10, num_dmpls: int = 8):
    """
    SMPL-H + DMPL の male/female BodyModel をロード
    """
    male_bm_path = body_models_root / "smplh" / "male" / "model.npz"
    male_dmpl_path = body_models_root / "dmpls" / "male" / "model.npz"
    female_bm_path = body_models_root / "smplh" / "female" / "model.npz"
    female_dmpl_path = body_models_root / "dmpls" / "female" / "model.npz"

    for p in [male_bm_path, male_dmpl_path, female_bm_path, female_dmpl_path]:
        if not p.exists():
            raise FileNotFoundError(f"Missing model file: {p}")

    male_bm = BodyModel(
        bm_fname=str(male_bm_path),
        num_betas=num_betas,
        num_dmpls=num_dmpls,
        dmpl_fname=str(male_dmpl_path),
    ).to(device)
    faces = c2c(male_bm.f)

    female_bm = BodyModel(
        bm_fname=str(female_bm_path),
        num_betas=num_betas,
        num_dmpls=num_dmpls,
        dmpl_fname=str(female_dmpl_path),
    ).to(device)

    return male_bm, female_bm, faces


TRANS_MATRIX = np.array(
    [[1.0, 0.0, 0.0],
     [0.0, 0.0, 1.0],
     [0.0, 1.0, 0.0]],
    dtype=np.float32,
)


def amass_to_pose(src_path: Path, save_path: Path, bm_male: BodyModel, bm_female: BodyModel,
                 device: torch.device, num_betas: int = 10, ex_fps: int = 20) -> int:
    """
    AMASS *.npz を読み、SMPL-H の関節位置 Jtr を npy で保存
    """
    bdata = np.load(str(src_path), allow_pickle=True)

    try:
        fps = int(bdata["mocap_framerate"])
        _ = bdata["trans"].shape[0]
    except Exception:
        return 0

    gender = str(bdata.get("gender", "male"))
    bm = bm_male if gender == "male" else bm_female

    down_sample = max(int(round(fps / ex_fps)), 1)

    bdata_poses = bdata["poses"][::down_sample, ...]
    bdata_trans = bdata["trans"][::down_sample, ...]

    betas = bdata["betas"][:num_betas]
    betas_rep = np.repeat(betas[np.newaxis], repeats=len(bdata_trans), axis=0)

    body_parms = {
        "root_orient": torch.tensor(bdata_poses[:, :3], dtype=torch.float32, device=device),
        "pose_body": torch.tensor(bdata_poses[:, 3:66], dtype=torch.float32, device=device),
        "pose_hand": torch.tensor(bdata_poses[:, 66:], dtype=torch.float32, device=device),
        "trans": torch.tensor(bdata_trans, dtype=torch.float32, device=device),
        "betas": torch.tensor(betas_rep, dtype=torch.float32, device=device),
    }

    with torch.no_grad():
        body = bm(**body_parms)

    pose_seq_np = body.Jtr.detach().cpu().numpy()
    pose_seq_np = np.dot(pose_seq_np, TRANS_MATRIX)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(save_path), pose_seq_np.astype(np.float32))
    return fps


def extract_amass(amass_root: Path, out_root: Path, body_models_root: Path, device_str: str,
                 num_betas: int, num_dmpls: int, ex_fps: int):
    device = pick_device(device_str)

    print("=== Device info ===")
    print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    print("torch:", torch.__version__)
    print("cuda_available:", torch.cuda.is_available())
    print("device_count:", torch.cuda.device_count())
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        for i in range(torch.cuda.device_count()):
            print(f"  cuda:{i} -> {torch.cuda.get_device_name(i)} cap={_sm_tag(torch.cuda.get_device_capability(i))}")
    print("using device:", device)
    print("===================")

    bm_male, bm_female, _faces = load_body_models(body_models_root, device, num_betas=num_betas, num_dmpls=num_dmpls)

    # 収集
    paths = []
    folders = []
    dataset_names = []
    for root, _dirs, files in os.walk(str(amass_root)):
        folders.append(root)
        for name in files:
            if not name.endswith(".npz"):
                continue
            # root: .../amass_data/<dataset>/<subdir...>
            parts = Path(root).parts
            dataset_name = parts[len(amass_root.parts)] if len(parts) > len(amass_root.parts) else "unknown"
            if dataset_name not in dataset_names:
                dataset_names.append(dataset_name)
            paths.append(os.path.join(root, name))

    # 出力フォルダ作成
    save_folders = [Path(folder).resolve().as_posix().replace(str(amass_root.resolve()), str(out_root.resolve())) for folder in folders]
    for folder in save_folders:
        Path(folder).mkdir(parents=True, exist_ok=True)

    group_path = [[p for p in paths if f"/{name}/" in p.replace("\\", "/")] for name in dataset_names]
    all_count = sum(len(ps) for ps in group_path)
    cur_count = 0

    for ps in group_path:
        if not ps:
            continue
        dataset_name = ps[0].replace("\\", "/").split("/")[-3]  # 近似
        pbar = tqdm(ps, desc=f"Processing: {dataset_name}")
        fps_last = 0
        for src in pbar:
            src_p = Path(src)
            save_p = Path(str(src_p).replace(str(amass_root), str(out_root)))
            save_p = save_p.with_suffix(".npy")
            fps_last = amass_to_pose(src_p, save_p, bm_male, bm_female, device, num_betas=num_betas, ex_fps=ex_fps)
        cur_count += len(ps)
        print(f"Processed / All (fps {fps_last}): {cur_count}/{all_count}")
        time.sleep(0.2)


def swap_left_right(data: np.ndarray) -> np.ndarray:
    """
    (T, J, 3) の左右入れ替え＋x反転
    """
    assert len(data.shape) == 3 and data.shape[-1] == 3
    data = data.copy()
    data[..., 0] *= -1
    right_chain = [2, 5, 8, 11, 14, 17, 19, 21]
    left_chain = [1, 4, 7, 10, 13, 16, 18, 20]
    left_hand_chain = [22, 23, 24, 34, 35, 36, 25, 26, 27, 31, 32, 33, 28, 29, 30]
    right_hand_chain = [43, 44, 45, 46, 47, 48, 40, 41, 42, 37, 38, 39, 49, 50, 51]

    tmp = data[:, right_chain].copy()
    data[:, right_chain] = data[:, left_chain]
    data[:, left_chain] = tmp

    if data.shape[1] > 24:
        tmp = data[:, right_hand_chain].copy()
        data[:, right_hand_chain] = data[:, left_hand_chain]
        data[:, left_hand_chain] = tmp
    return data


def build_joints(index_csv: Path, save_dir: Path, fps: int):
    import pandas as pd
    from os.path import join as pjoin

    save_dir.mkdir(parents=True, exist_ok=True)
    index_file = pd.read_csv(str(index_csv))
    total_amount = index_file.shape[0]

    for i in tqdm(range(total_amount)):
        source_path = str(index_file.loc[i]["source_path"])
        source_path = Path("./HumanML3D") / source_path
        new_name = str(index_file.loc[i]["new_name"])
        try:
            data = np.load(source_path)
        except Exception as e:
            print(f"[warn] Failed to load {source_path}: {e}", file=sys.stderr)
            continue
        start_frame = int(index_file.loc[i]["start_frame"])
        end_frame = int(index_file.loc[i]["end_frame"])

        if "humanact12" not in source_path:
            if "Eyes_Japan_Dataset" in source_path:
                data = data[3 * fps :]
            if "MPI_HDM05" in source_path:
                data = data[3 * fps :]
            if "TotalCapture" in source_path:
                data = data[1 * fps :]
            if "MPI_Limits" in source_path:
                data = data[1 * fps :]
            if "Transitions_mocap" in source_path:
                data = data[int(0.5 * fps) :]

            data = data[start_frame:end_frame]
            data[..., 0] *= -1

        data_m = swap_left_right(data)

        np.save(pjoin(str(save_dir), new_name), data)
        np.save(pjoin(str(save_dir), "M" + new_name), data_m)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("extract_amass", help="AMASS npz を pose npy に変換")
    p1.add_argument("--amass_root", type=str, default="./amass_data")
    p1.add_argument("--out_root", type=str, default="./HumanML3D/pose_data")
    p1.add_argument("--body_models_root", type=str, default="./body_models")
    p1.add_argument("--device", type=str, default="auto", help='auto / cpu / cuda / cuda:0 など')
    p1.add_argument("--num_betas", type=int, default=10)
    p1.add_argument("--num_dmpls", type=int, default=8)
    p1.add_argument("--ex_fps", type=int, default=20)
    # p1.add_argument("--ex_fps", type=int, default=100)

    p2 = sub.add_parser("build_joints", help="index.csv から joints を切り出して保存")
    p2.add_argument("--index_csv", type=str, default="./index.csv")
    p2.add_argument("--save_dir", type=str, default="./HumanML3D/joints")
    p2.add_argument("--fps", type=int, default=20)
    # p2.add_argument("--fps", type=int, default=100)

    args = parser.parse_args()

    if args.cmd == "extract_amass":
        extract_amass(
            amass_root=Path(args.amass_root),
            out_root=Path(args.out_root),
            body_models_root=Path(args.body_models_root),
            device_str=args.device,
            num_betas=args.num_betas,
            num_dmpls=args.num_dmpls,
            ex_fps=args.ex_fps,
        )
    elif args.cmd == "build_joints":
        build_joints(index_csv=Path(args.index_csv), save_dir=Path(args.save_dir), fps=args.fps)
    else:
        raise RuntimeError("Unknown command")


if __name__ == "__main__":
    main()
