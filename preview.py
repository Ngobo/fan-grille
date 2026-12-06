"""Превью решётки: слева лицевая сторона, справа вид в три четверти со стороны втулки.

Запуск:  .venv/bin/python preview.py <модель.stl> <картинка.png>
Рисует методом художника с плоской заливкой, без OpenGL: нужны только trimesh и Pillow.
"""
import sys

import numpy as np
import trimesh
from PIL import Image, ImageDraw

W, H = 1800, 900        # итоговый размер картинки
AA = 2                  # сглаживание: рисуем крупнее и уменьшаем
FILL = 0.86             # доля высоты кадра, которую занимает деталь
BG = (40, 46, 44)
BASE = np.array([250, 250, 244])
LIGHT = np.array([-0.45, 0.55, 0.70])
AMBIENT = 0.36


def rot_x(deg):
    a = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def draw(img: ImageDraw.ImageDraw, mesh: trimesh.Trimesh, view: np.ndarray, center, scale):
    """Ортографическая проекция; камера смотрит вдоль -z повёрнутой модели."""
    v = (mesh.vertices - mesh.bounds.mean(axis=0)) @ view.T
    n = mesh.face_normals @ view.T
    tri = v[mesh.faces]
    visible = n[:, 2] > 1e-6
    tri, n = tri[visible], n[visible]
    order = np.argsort(tri[:, :, 2].mean(axis=1))      # дальние первыми
    light = LIGHT / np.linalg.norm(LIGHT)
    shade = AMBIENT + (1 - AMBIENT) * np.clip(n @ light, 0, 1)
    colors = (BASE * shade[:, None]).astype(int)
    cx, cy = center
    for i in order:
        pts = [(cx + x * scale, cy - y * scale) for x, y, _ in tri[i]]
        c = tuple(colors[i])
        img.polygon(pts, fill=c, outline=c)


def render(stl: str, png: str):
    mesh = trimesh.load(stl)
    big = Image.new("RGB", (W * AA, H * AA), BG)
    d = ImageDraw.Draw(big)
    scale = FILL * H * AA / mesh.extents[:2].max()
    # Лицевая сторона: деталь лежит лицом на z = 0, смотрим снизу.
    draw(d, mesh, rot_x(180), (W * AA / 4, H * AA / 2), scale)
    # Втулкой вверх, камера наклонена на 60° от вертикали.
    draw(d, mesh, rot_x(-60), (W * AA * 3 / 4, H * AA / 2), scale)
    big.resize((W, H), Image.LANCZOS).save(png)


if __name__ == "__main__":
    render(sys.argv[1], sys.argv[2])
