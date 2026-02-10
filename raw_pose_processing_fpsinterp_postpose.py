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




def compute_resample_fractions(n_in: int, fps_in: float, fps_out: float):
    """
    Compute fractional indices for time-based resampling from fps_in to fps_out.

    Returns:
      i0: int64 [n_out]   floor indices
      i1: int64 [n_out]   ceil indices (clipped)
      w : float64 [n_out] fractional weights in [0,1], so that:
            out[t] = (1-w[t]) * x[i0[t]] + w[t] * x[i1[t]]

    Notes:
    - n_out is chosen so that the last output frame corresponds to the last input frame time.
    - Works for downsample and upsample.
    """
    if n_in <= 0:
        return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.float64)

    if fps_in <= 0 or fps_out <= 0:
        # fallback: identity
        i0 = np.arange(n_in, dtype=np.int64)
        return i0, i0.copy(), np.zeros((n_in,), dtype=np.float64)

    if abs(float(fps_in) - float(fps_out)) < 1e-8:
        i0 = np.arange(n_in, dtype=np.int64)
        return i0, i0.copy(), np.zeros((n_in,), dtype=np.float64)

    duration = (n_in - 1) / float(fps_in)  # time of last input frame
    n_out = int(round(duration * float(fps_out))) + 1
    n_out = max(1, n_out)

    t_out = np.arange(n_out, dtype=np.float64) / float(fps_out)
    x = t_out * float(fps_in)  # fractional index in input space

    i0 = np.floor(x).astype(np.int64)
    w = (x - i0.astype(np.float64)).astype(np.float64)
    i0 = np.clip(i0, 0, n_in - 1)

    i1 = i0 + 1
    i1 = np.clip(i1, 0, n_in - 1)

    # if we hit the last frame, force w=0 and i1=i0 to avoid mixing beyond boundary
    last_mask = (i0 == (n_in - 1))
    if np.any(last_mask):
        i1[last_mask] = i0[last_mask]
        w[last_mask] = 0.0

    return i0, i1, w


def linear_resample(arr: np.ndarray, i0: np.ndarray, i1: np.ndarray, w: np.ndarray) -> np.ndarray:
    """
    Linear interpolation resampling along the first axis (time).

    arr: [n_in, ...]
    i0,i1,w: from compute_resample_fractions

    Returns: [n_out, ...] with dtype preserved (float arrays recommended).
    """
    if arr.ndim < 1:
        return arr

    a0 = arr[i0]
    a1 = arr[i1]

    # reshape w to broadcast across remaining dims
    w_shape = (len(w),) + (1,) * (arr.ndim - 1)
    w_b = w.reshape(w_shape)

    out = (1.0 - w_b) * a0 + w_b * a1
    return out.astype(arr.dtype, copy=False)

def amass_to_pose(src_path: Path, save_path: Path, bm_male: BodyModel, bm_female: BodyModel,
                 device: torch.device, num_betas: int = 10, ex_fps: int = 20, chunk_size: int = 256) -> int:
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
    # Do NOT resample poses/trans before BodyModel. Compute joints at original FPS first.
    bdata_poses = bdata["poses"]
    bdata_trans = bdata["trans"]
    betas = np.asarray(bdata["betas"][:num_betas], dtype=np.float32)

    T = int(bdata_trans.shape[0])
    if chunk_size is None or int(chunk_size) <= 0:
        chunk_size = T
    chunk_size = int(chunk_size)

    # Run BodyModel in time chunks to avoid CUDA OOM (adaptive: halve chunk_size on OOM)
    cur_chunk = max(1, chunk_size)
    while True:
        jtrs = []
        try:
            with torch.no_grad():
                for s in range(0, T, cur_chunk):
                    e = min(T, s + cur_chunk)

                    pose_chunk = np.asarray(bdata_poses[s:e], dtype=np.float32)
                    trans_chunk = np.asarray(bdata_trans[s:e], dtype=np.float32)
                    betas_chunk = np.repeat(betas[np.newaxis, :], repeats=(e - s), axis=0)

                    body_parms = {
                        "root_orient": torch.from_numpy(pose_chunk[:, :3]).to(device),
                        "pose_body": torch.from_numpy(pose_chunk[:, 3:66]).to(device),
                        "pose_hand": torch.from_numpy(pose_chunk[:, 66:]).to(device),
                        "trans": torch.from_numpy(trans_chunk).to(device),
                        "betas": torch.from_numpy(betas_chunk).to(device),
                    }

                    body = None
                    try:
                        body = bm(**body_parms)
                        jtr = body.Jtr.detach().cpu().numpy()
                        jtrs.append(jtr)
                    finally:
                        del body_parms
                        if body is not None:
                            del body
                        if device.type == "cuda":
                            torch.cuda.empty_cache()

            break  # success
        except RuntimeError as e:
            msg = str(e).lower()
            if device.type == "cuda" and ("out of memory" in msg or "cuda error: out of memory" in msg) and cur_chunk > 1:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                new_chunk = max(1, cur_chunk // 2)
                print(f"[warn] CUDA OOM while processing {src_path.name}. Reduce chunk_size: {cur_chunk} -> {new_chunk}", file=sys.stderr)
                cur_chunk = new_chunk
                continue
            raise

    pose_seq_np = np.concatenate(jtrs, axis=0)
    pose_seq_np = np.dot(pose_seq_np, TRANS_MATRIX)

    # Resample joints sequence AFTER computing pose_seq_np (linear interpolation in time)
    i0, i1, w = compute_resample_fractions(n_in=pose_seq_np.shape[0], fps_in=float(fps), fps_out=float(ex_fps))
    pose_seq_np = linear_resample(pose_seq_np, i0, i1, w)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(save_path), pose_seq_np.astype(np.float32))
    return int(ex_fps)


def extract_amass(amass_root: Path, out_root: Path, body_models_root: Path, device_str: str,
                 num_betas: int, num_dmpls: int, ex_fps: int, chunk_size: int = 256):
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
            # Skip if output already exists (avoid re-processing)
            if save_p.exists() and save_p.is_file() and save_p.stat().st_size > 0:
                continue
            fps_last = amass_to_pose(src_p, save_p, bm_male, bm_female, device, num_betas=num_betas, ex_fps=ex_fps, chunk_size=chunk_size)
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


def build_joints(index_csv: Path, save_dir: Path, fps: int, index_fps: int = 20):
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


        # index.csv の start/end は通常 20 FPS 前提のフレーム番号。

        # fps を変更した場合は、時間が一致するようにスケーリングしてから切り出す。

        if index_fps > 0 and fps > 0 and fps != index_fps:
            scale = float(fps) / float(index_fps)
            start_frame = int(round(start_frame * scale))
            end_frame = int(round(end_frame * scale))

        if "humanact12" not in source_path.name:
            if "Eyes_Japan_Dataset" in source_path.name:
                data = data[3 * fps :]
            if "MPI_HDM05" in source_path.name:
                data = data[3 * fps :]
            if "TotalCapture" in source_path.name:
                data = data[1 * fps :]
            if "MPI_Limits" in source_path.name:
                data = data[1 * fps :]
            if "Transitions_mocap" in source_path.name:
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
    # p1.add_argument("--ex_fps", type=int, default=20)
    p1.add_argument("--ex_fps", type=int, default=100)
    p1.add_argument("--chunk_size", type=int, default=256, help="Time-chunk size for BodyModel forward to avoid OOM (auto-halved on OOM)")

    p2 = sub.add_parser("build_joints", help="index.csv から joints を切り出して保存")
    p2.add_argument("--index_csv", type=str, default="./index.csv")
    p2.add_argument("--save_dir", type=str, default="./HumanML3D/joints")
    # p2.add_argument("--fps", type=int, default=20)
    p2.add_argument("--fps", type=int, default=100)
    p2.add_argument("--index_fps", type=int, default=20, help="FPS assumed by index.csv start/end frames (default: 20)")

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
            chunk_size=args.chunk_size,
        )
    elif args.cmd == "build_joints":
        build_joints(index_csv=Path(args.index_csv), save_dir=Path(args.save_dir), fps=args.fps, index_fps=args.index_fps)
    else:
        raise RuntimeError("Unknown command")


if __name__ == "__main__":
    main()
