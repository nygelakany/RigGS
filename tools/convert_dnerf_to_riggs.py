#!/usr/bin/env python3
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.morphology import thin


def read_transforms(src, split):
    root_file = src / f"transforms_{split}.json"
    split_file = src / split / "transforms.json"
    if root_file.exists():
        return root_file, json.loads(root_file.read_text())
    if split_file.exists():
        return split_file, json.loads(split_file.read_text())
    raise FileNotFoundError(f"Missing transforms for split '{split}'")


def resolve_frame_path(src, split, frame_path):
    rel = frame_path[2:] if frame_path.startswith("./") else frame_path
    path = src / rel
    if path.suffix:
        return path
    png = path.with_suffix(".png")
    if png.exists():
        return png
    jpg = path.with_suffix(".jpg")
    if jpg.exists():
        return jpg
    return src / split / (Path(rel).name + ".png")


def mask_from_image(arr):
    if arr.ndim == 3 and arr.shape[2] == 4:
        return arr[..., 3] > 0, "RGBA"
    if arr.ndim == 3:
        return (arr[..., :3] > 8).any(axis=-1), "RGB"
    return arr > 8, "L"


def save_rgba_image(src_path, dst_path):
    image = Image.open(src_path)
    arr = np.array(image)
    mask, mode = mask_from_image(arr)
    if mode == "RGBA":
        out = image.convert("RGBA")
    else:
        rgb = image.convert("RGB")
        alpha = Image.fromarray((mask.astype(np.uint8) * 255), mode="L")
        out = Image.merge("RGBA", (*rgb.split(), alpha))
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(dst_path)
    return mode, out.size, mask.mean()


def save_thinned(mask_path, dst_path):
    arr = np.array(Image.open(mask_path).convert("RGBA"))
    mask = arr[..., 3] > 0
    skeleton = thin(mask.astype(np.uint8)).astype(np.uint8) * 255
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(skeleton, mode="L").save(dst_path)


def convert(src, dst):
    dst.mkdir(parents=True, exist_ok=True)
    stats = []
    camera_count = 0
    structures = set()

    for split in ("train", "test"):
        tf_path, tf = read_transforms(src, split)
        frames = tf.get("frames", [])
        camera_count += len(frames)
        out_tf = dst / f"transforms_{split}.json"
        out_tf.write_text(json.dumps(tf, indent=2))
        structures.add(out_tf.relative_to(dst).as_posix())

        for frame in frames:
            src_img = resolve_frame_path(src, split, frame["file_path"])
            if not src_img.exists():
                raise FileNotFoundError(src_img)
            rel = frame["file_path"][2:] if frame["file_path"].startswith("./") else frame["file_path"]
            rel_path = Path(rel)
            if not rel_path.suffix:
                rel_path = rel_path.with_suffix(".png")
            dst_img = dst / rel_path
            mode, size, coverage = save_rgba_image(src_img, dst_img)
            stats.append((split, mode, size, coverage))
            structures.add(f"{split}/")

            if split == "train":
                save_thinned(dst_img, dst / "train_thinned" / f"{dst_img.stem}_thinned.png")
                structures.add("train_thinned/")

    val_tf = src / "transforms_val.json"
    if val_tf.exists():
        shutil.copy2(val_tf, dst / "transforms_val.json")
        structures.add("transforms_val.json")
    points = src / "points3d.ply"
    if points.exists():
        shutil.copy2(points, dst / "points3d.ply")
        structures.add("points3d.ply")

    coverages = np.array([s[3] for s in stats], dtype=np.float64)
    sizes = sorted({s[2] for s in stats})
    modes = sorted({s[1] for s in stats})
    split_counts = {split: sum(1 for s in stats if s[0] == split) for split in ("train", "test")}

    print(f"Converted frames: {len(stats)} ({split_counts})")
    print(f"Image resolution: {sizes}")
    print(f"Input image modes: {modes}")
    print(f"Camera poses: {camera_count}")
    print(
        "Mask coverage min/mean/max: "
        f"{coverages.min():.6f}/{coverages.mean():.6f}/{coverages.max():.6f}"
    )
    print("Output folder structure:")
    for item in sorted(structures):
        print(f"  {item}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--src",
        default="/home/nygel/repos/speede3dgs/data/D-NeRF/jumpingjacks",
        help="Input D-NeRF scene directory",
    )
    parser.add_argument(
        "--dst",
        default="/home/nygel/repos/RigGS/data/dnerf_jumpingjacks_riggs",
        help="Output RigGS-compatible scene directory",
    )
    args = parser.parse_args()
    convert(Path(args.src), Path(args.dst))


if __name__ == "__main__":
    main()
