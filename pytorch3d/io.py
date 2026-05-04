from plyfile import PlyData
import torch


def load_ply(path, **kwargs):
    ply = PlyData.read(path)
    vertices = ply["vertex"]
    verts = torch.tensor(
        list(zip(vertices["x"], vertices["y"], vertices["z"])),
        dtype=torch.float32,
    )
    faces = None
    if "face" in ply:
        faces = torch.tensor([f[0] for f in ply["face"].data], dtype=torch.int64)
    return verts, faces
