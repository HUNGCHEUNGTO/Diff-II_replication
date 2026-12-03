import argparse
import json
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm.auto import tqdm
from transformers import AutoImageProcessor, AutoModel

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def get_default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_train_txt(datasets: str, shot: str, train_txt: Optional[str]) -> Optional[str]:
    if train_txt:
        return train_txt
    if "imb" in datasets:
        return os.path.join("datasets", datasets, "train.txt")
    return os.path.join("datasets", datasets, shot, "train.txt")


def load_real_images_by_class(train_txt: str) -> Dict[str, List[str]]:
    real_map: Dict[str, List[str]] = defaultdict(list)
    with open(train_txt, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            img_path = line.split()[0]
            category = Path(img_path).parent.name
            real_map[category].append(img_path)
    return real_map


def list_image_files(directory: str) -> List[str]:
    if not os.path.isdir(directory):
        return []
    files = []
    for name in sorted(os.listdir(directory)):
        if name.startswith("."):
            continue
        ext = os.path.splitext(name)[1].lower()
        if ext in IMAGE_EXTS:
            files.append(os.path.join(directory, name))
    return files


class DINOv2Embedder:
    def __init__(self, model_name: str = "facebook/dinov2-base", device: str = "cuda", batch_size: int = 64):
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name, torch_dtype=self.dtype).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def encode(self, image_paths: List[str]) -> torch.Tensor:
        if not image_paths:
            return torch.empty((0, 0), dtype=torch.float32)

        feats = []
        for i in range(0, len(image_paths), self.batch_size):
            batch_paths = image_paths[i : i + self.batch_size]
            images = [Image.open(p).convert("RGB") for p in batch_paths]
            inputs = self.processor(images=images, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(device=self.device, dtype=self.dtype)
            outputs = self.model(pixel_values=pixel_values)
            # Use CLS token representation and L2-normalize in float32 for cosine similarity
            cls_emb = outputs.last_hidden_state[:, 0, :].float()
            cls_emb = F.normalize(cls_emb, p=2, dim=-1)
            feats.append(cls_emb.cpu())

        return torch.cat(feats, dim=0)


def dedup_class(
    syn_paths: List[str],
    e_syn: torch.Tensor,
    e_real: torch.Tensor,
    tau_real: float,
    tau_syn: float,
    min_keep: int = 5,
    target_k: Optional[int] = None,
) -> Tuple[List[str], Dict[str, int]]:
    """Filter synthetic images for a single class using DINOv2 cosine similarity.

    1. Drop synthetic images whose max cosine similarity to any real image > tau_real.
    2. Sort remaining candidates by lowest max similarity to real images (most novel first),
       then greedily keep images whose max cosine similarity to already-kept images <= tau_syn.
    3. If fewer than `min_keep` survive, backfill via farthest-point selection against
       (real U kept) so no class collapses to an empty or near-empty pool.
    """
    n_syn = len(syn_paths)
    if n_syn == 0:
        return [], {"total": 0, "dropped_real": 0, "dropped_syn": 0, "backfilled": 0, "kept": 0}

    if e_real.numel() > 0:
        max_sim_real = (e_syn @ e_real.T).max(dim=1).values
    else:
        max_sim_real = torch.full((n_syn,), -1.0, dtype=torch.float32)

    # Order most novel (least similar to real shots) first
    order = torch.argsort(max_sim_real).tolist()

    kept_idx: List[int] = []
    dropped_real = 0
    dropped_syn = 0

    for idx in order:
        if max_sim_real[idx].item() > tau_real:
            dropped_real += 1
            continue
        if kept_idx:
            sim_to_kept = (e_syn[idx] @ e_syn[kept_idx].T).max().item()
            if sim_to_kept > tau_syn:
                dropped_syn += 1
                continue
        kept_idx.append(idx)
        if target_k is not None and len(kept_idx) >= target_k:
            break

    # Farthest-point backfill if below min_keep
    needed = min(min_keep, n_syn)
    if target_k is not None:
        needed = min(needed, target_k)

    backfilled = 0
    kept_set = set(kept_idx)
    while len(kept_idx) < needed:
        remaining = [i for i in range(n_syn) if i not in kept_set]
        if not remaining:
            break
        if e_real.numel() > 0 and kept_idx:
            ref = torch.cat([e_real, e_syn[kept_idx]], dim=0)
        elif kept_idx:
            ref = e_syn[kept_idx]
        else:
            ref = e_real

        if ref.numel() == 0:
            best_i = remaining[0]
        else:
            max_sims = (e_syn[remaining] @ ref.T).max(dim=1).values
            best_i = remaining[int(torch.argmin(max_sims).item())]

        kept_idx.append(best_i)
        kept_set.add(best_i)
        backfilled += 1

    kept_paths = [syn_paths[i] for i in kept_idx]
    counts = {
        "total": n_syn,
        "dropped_real": dropped_real,
        "dropped_syn": dropped_syn,
        "backfilled": backfilled,
        "kept": len(kept_paths),
    }
    return kept_paths, counts


def upper_triangle_values(sim_matrix: torch.Tensor) -> np.ndarray:
    n = sim_matrix.shape[0]
    if n < 2:
        return np.array([], dtype=np.float32)
    idx = torch.triu_indices(n, n, offset=1)
    return sim_matrix[idx[0], idx[1]].numpy()


def summarize_array(arr: np.ndarray) -> Dict[str, float]:
    if arr.size == 0:
        return {}
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
    }


def write_kept_images(kept_paths: List[str], out_class_dir: str, copy_mode: str) -> None:
    os.makedirs(out_class_dir, exist_ok=True)
    for src in kept_paths:
        dst = os.path.join(out_class_dir, os.path.basename(src))
        if os.path.lexists(dst):
            os.remove(dst)
        if copy_mode == "symlink":
            os.symlink(os.path.abspath(src), dst)
        else:
            shutil.copy2(src, dst)


def run_random_match_control(args: argparse.Namespace) -> None:
    with open(args.random_match_stats, "r") as f:
        stats = json.load(f)

    per_class_counts = stats.get("per_class", {})
    if not per_class_counts:
        raise ValueError(f"No 'per_class' entries found in {args.random_match_stats}")

    rng = random.Random(args.seed)
    total_orig = 0
    total_kept = 0
    per_class_out = {}

    for category, info in tqdm(sorted(per_class_counts.items()), desc="Random-matched sampling"):
        k = info["kept"] if isinstance(info, dict) else int(info)
        syn_paths = list_image_files(os.path.join(args.syn_dir, category))
        total_orig += len(syn_paths)
        k = min(k, len(syn_paths))
        kept_paths = rng.sample(syn_paths, k) if k > 0 else []
        total_kept += len(kept_paths)
        write_kept_images(kept_paths, os.path.join(args.out_dir, category), args.copy_mode)
        per_class_out[category] = {"total": len(syn_paths), "kept": len(kept_paths)}

    print(f"[Random-Matched Control] Kept {total_kept}/{total_orig} images -> {args.out_dir}")
    if args.stats_file:
        os.makedirs(os.path.dirname(args.stats_file) or ".", exist_ok=True)
        with open(args.stats_file, "w") as f:
            json.dump(
                {
                    "mode": "random_match_control",
                    "source_stats": args.random_match_stats,
                    "seed": args.seed,
                    "total_original": total_orig,
                    "total_kept": total_kept,
                    "per_class": per_class_out,
                },
                f,
                indent=2,
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Deduplicate Diff-II synthetic images per class using DINOv2 cosine similarity."
    )
    parser.add_argument("--datasets", type=str, required=True, help="Dataset name (e.g., cub, car, pet, aircraft, imb_cub_0.01)")
    parser.add_argument("--shot", type=str, default="5shot", help="Few-shot split (e.g., 5shot, 10shot)")
    parser.add_argument("--syn_dir", type=str, required=True, help="Input directory of synthetic images (e.g., syn/cub/5shot/ours_0.3_5.0)")
    parser.add_argument("--out_dir", type=str, default="", help="Output directory for deduplicated images (required unless --dry_run)")
    parser.add_argument("--train_txt", type=str, default="", help="Optional explicit path to real train.txt; auto-inferred if omitted")
    parser.add_argument("--skip_real", action="store_true", help="Skip Syn-vs-Real filtering and only deduplicate Syn-vs-Syn")

    parser.add_argument("--model_name", type=str, default="facebook/dinov2-base", help="HuggingFace DINOv2 model name")
    parser.add_argument("--device", type=str, default=get_default_device(), help="Device: cuda, mps, or cpu")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for DINOv2 feature extraction")

    parser.add_argument("--tau_real", type=float, default=0.90, help="Max allowed cosine similarity between a synthetic and real image (set 1.0 to disable)")
    parser.add_argument("--tau_syn", type=float, default=0.88, help="Max allowed cosine similarity between two kept synthetic images")
    parser.add_argument("--min_keep", type=int, default=5, help="Minimum synthetic images to keep per class (farthest-point backfill)")
    parser.add_argument("--target_k", type=int, default=None, help="Optional max synthetic images to keep per class (for oversample+dedup)")

    parser.add_argument("--copy_mode", type=str, choices=["symlink", "copy"], default="symlink", help="How to populate --out_dir")
    parser.add_argument("--stats_file", type=str, default="", help="Path to write JSON summary stats (kept outside class folders)")

    parser.add_argument("--dry_run", action="store_true", help="Print similarity distributions and threshold sweep without writing image files")
    parser.add_argument(
        "--sweep_thresholds",
        type=float,
        nargs="+",
        default=[0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.95],
        help="Cosine similarity thresholds to evaluate during --dry_run",
    )

    parser.add_argument(
        "--random_match_stats",
        type=str,
        default="",
        help="Optional stats JSON from a dedup run; randomly subsamples the exact same per-class counts as a control",
    )
    parser.add_argument("--seed", type=int, default=2020, help="Random seed for --random_match_stats")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    if not args.dry_run and not args.out_dir:
        raise ValueError("--out_dir is required unless --dry_run is set.")

    # Warn if out_dir omits the shot substring required by train_classifier.py
    if args.out_dir and "imb" not in args.datasets and args.shot not in args.out_dir:
        print(
            f"[WARNING] '{args.shot}' is not in --out_dir ('{args.out_dir}'). "
            f"train_classifier.py infers the shot from args.syn_dir, so include '{args.shot}' in the path."
        )

    if args.random_match_stats:
        run_random_match_control(args)
        return

    if not os.path.isdir(args.syn_dir):
        raise FileNotFoundError(f"Synthetic directory not found: {args.syn_dir}")

    categories = sorted(
        d for d in os.listdir(args.syn_dir)
        if not d.startswith(".") and os.path.isdir(os.path.join(args.syn_dir, d))
    )
    if not categories:
        raise RuntimeError(f"No class subdirectories found in {args.syn_dir}")

    real_by_class: Dict[str, List[str]] = {}
    if not args.skip_real:
        train_txt = resolve_train_txt(args.datasets, args.shot, args.train_txt or None)
        if train_txt and os.path.isfile(train_txt):
            real_by_class = load_real_images_by_class(train_txt)
            print(f"Loaded real training list from {train_txt} ({len(real_by_class)} classes).")
        else:
            print(
                f"[WARNING] Real train list not found at '{train_txt}'. "
                f"Proceeding with Syn-vs-Syn deduplication only (pass --train_txt to specify it)."
            )

    print(f"Loading DINOv2 model '{args.model_name}' on device '{args.device}'...")
    embedder = DINOv2Embedder(model_name=args.model_name, device=args.device, batch_size=args.batch_size)

    # Precompute embeddings per class
    class_cache = {}
    real_real_sims = []
    syn_real_max_sims = []
    syn_syn_sims = []

    for category in tqdm(categories, desc="Extracting DINOv2 embeddings"):
        syn_paths = list_image_files(os.path.join(args.syn_dir, category))
        real_paths = [p for p in real_by_class.get(category, []) if os.path.isfile(p)]

        e_syn = embedder.encode(syn_paths)
        e_real = embedder.encode(real_paths) if real_paths else torch.empty((0, 0), dtype=torch.float32)
        class_cache[category] = (syn_paths, e_syn, e_real)

        if e_real.shape[0] >= 2:
            real_real_sims.append(upper_triangle_values(e_real @ e_real.T))
        if e_syn.shape[0] >= 1 and e_real.shape[0] >= 1:
            syn_real_max_sims.append((e_syn @ e_real.T).max(dim=1).values.numpy())
        if e_syn.shape[0] >= 2:
            syn_syn_sims.append(upper_triangle_values(e_syn @ e_syn.T))

    rr_arr = np.concatenate(real_real_sims) if real_real_sims else np.array([], dtype=np.float32)
    sr_arr = np.concatenate(syn_real_max_sims) if syn_real_max_sims else np.array([], dtype=np.float32)
    ss_arr = np.concatenate(syn_syn_sims) if syn_syn_sims else np.array([], dtype=np.float32)

    sim_summary = {
        "real_vs_real": summarize_array(rr_arr),
        "syn_vs_real_max": summarize_array(sr_arr),
        "syn_vs_syn": summarize_array(ss_arr),
    }

    print("\n=== DINOv2 Cosine Similarity Diagnostics ===")
    for name, s in sim_summary.items():
        if s:
            print(
                f"  {name:16s} | n={s['count']:7d} | mean={s['mean']:.4f} | "
                f"p50={s['p50']:.4f} | p90={s['p90']:.4f} | p95={s['p95']:.4f} | max={s['max']:.4f}"
            )
        else:
            print(f"  {name:16s} | (no pairs available)")

    if args.dry_run:
        print("\n=== Dry-Run Threshold Sweep (tau_real = tau_syn = tau) ===")
        print(f"{'tau':>6s} | {'kept / total':>14s} | {'removed %':>9s} | {'min/mean/max per class':>24s} | {'backfilled':>10s}")
        print("-" * 76)
        sweep_results = []
        for tau in args.sweep_thresholds:
            tot, kept, back = 0, 0, 0
            per_cls_kept = []
            for category in categories:
                syn_paths, e_syn, e_real = class_cache[category]
                _, c = dedup_class(
                    syn_paths,
                    e_syn,
                    e_real,
                    tau_real=tau,
                    tau_syn=tau,
                    min_keep=args.min_keep,
                    target_k=args.target_k,
                )
                tot += c["total"]
                kept += c["kept"]
                back += c["backfilled"]
                per_cls_kept.append(c["kept"])

            rem_pct = 100.0 * (tot - kept) / max(tot, 1)
            min_k, mean_k, max_k = min(per_cls_kept), float(np.mean(per_cls_kept)), max(per_cls_kept)
            print(
                f"{tau:6.2f} | {kept:6d} / {tot:<5d} | {rem_pct:8.2f}% | "
                f"{min_k:5d} / {mean_k:6.2f} / {max_k:<5d} | {back:10d}"
            )
            sweep_results.append(
                {
                    "tau": tau,
                    "total": tot,
                    "kept": kept,
                    "removed_pct": rem_pct,
                    "min_per_class": min_k,
                    "mean_per_class": mean_k,
                    "max_per_class": max_k,
                    "backfilled": back,
                }
            )

        if args.stats_file:
            os.makedirs(os.path.dirname(args.stats_file) or ".", exist_ok=True)
            with open(args.stats_file, "w") as f:
                json.dump(
                    {
                        "mode": "dry_run",
                        "args": vars(args),
                        "similarity_diagnostics": sim_summary,
                        "sweep": sweep_results,
                    },
                    f,
                    indent=2,
                )
            print(f"\nSaved dry-run diagnostics to {args.stats_file}")
        return

    # Full deduplication run
    total_orig = 0
    total_kept = 0
    total_drop_real = 0
    total_drop_syn = 0
    total_backfilled = 0
    per_class_stats = {}

    for category in tqdm(categories, desc="Writing deduplicated images"):
        syn_paths, e_syn, e_real = class_cache[category]
        kept_paths, c = dedup_class(
            syn_paths,
            e_syn,
            e_real,
            tau_real=args.tau_real,
            tau_syn=args.tau_syn,
            min_keep=args.min_keep,
            target_k=args.target_k,
        )
        write_kept_images(kept_paths, os.path.join(args.out_dir, category), args.copy_mode)

        total_orig += c["total"]
        total_kept += c["kept"]
        total_drop_real += c["dropped_real"]
        total_drop_syn += c["dropped_syn"]
        total_backfilled += c["backfilled"]
        per_class_stats[category] = c

    rem_pct = 100.0 * (total_orig - total_kept) / max(total_orig, 1)
    print(
        f"\nDeduplication complete: kept {total_kept}/{total_orig} images "
        f"({rem_pct:.2f}% removed; dropped_real={total_drop_real}, "
        f"dropped_syn={total_drop_syn}, backfilled={total_backfilled})."
    )
    print(f"Output directory: {args.out_dir}")

    stats_path = args.stats_file
    if not stats_path:
        safe_name = os.path.basename(os.path.normpath(args.out_dir))
        stats_path = os.path.join("dedup_stats", f"{args.datasets}_{args.shot}_{safe_name}.json")
    os.makedirs(os.path.dirname(stats_path) or ".", exist_ok=True)
    with open(stats_path, "w") as f:
        json.dump(
            {
                "mode": "deduplicate",
                "args": vars(args),
                "similarity_diagnostics": sim_summary,
                "summary": {
                    "total_original": total_orig,
                    "total_kept": total_kept,
                    "removed_pct": rem_pct,
                    "dropped_real": total_drop_real,
                    "dropped_syn": total_drop_syn,
                    "backfilled": total_backfilled,
                },
                "per_class": per_class_stats,
            },
            f,
            indent=2,
        )
    print(f"Saved stats to {stats_path}")


if __name__ == "__main__":
    main()
