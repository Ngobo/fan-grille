"""Решётки в круглое отверстие в ДСП 16 мм.

  140 — вытяжка: отверстие Ø140 в боковой стенке, за ним вентилятор ARCTIC P14.
  60  — приток: два отверстия Ø60 в дверце, изнутри сетка-фильтр
        и съёмное кольцо, которое её прижимает.

Запуск:  .venv/bin/python grille.py [A] [B] [ring]   (без аргументов — всё)
  A    — «Кольца»: концентрические щели с перемычками в шахматном порядке
  B    — «Вихрь»: изогнутые лучи и кольца жёсткости
  ring — прижимное кольцо фильтра для решёток 60
Решётки собираются в обоих размерах:
  <папка варианта>/grille_<размер>_<вариант>.3mf и .stl
  filter-ring-60/filter_ring_60.3mf и .stl

Решётка стоит лицевой стороной на z = 0 (так её и печатать), втулка смотрит вверх.
"""
import ctypes
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import lib3mf
import numpy as np
import trimesh
from manifold3d import CrossSection, Manifold, Mesh, triangulate

# --- Общие параметры, мм ---------------------------------------------------
BOARD_T = 16.0          # толщина ДСП
GLUE_GAP = 0.2          # зазор под клей на сторону
SLEEVE_WALL = 2.0       # толщина стенки втулки
FLANGE_T = 3.0          # толщина фланца и решётки
CHAMFER = 0.6           # фаска на лицевой кромке фланца
RIB = 1.6               # толщина рёбер и перемычек
RIB_CHAMFER = 0.4       # фаска по кромкам щелей с обеих сторон (0 — без фаски)
SEGMENTS = 360          # гладкость окружностей


@dataclass(frozen=True)
class Size:
    hole_d: float           # диаметр отверстия в ДСП
    sleeve_depth: float     # насколько втулка заходит в отверстие
    flange_d: float         # наружный диаметр фланца
    hub_d: float            # центральный диск
    rings: int              # A: число кольцевых щелей
    bridge_step: float      # A: примерный шаг перемычек по окружности
    swirl_rings: tuple      # B: радиусы осей колец жёсткости
    swirl_spokes: tuple     # B: лучей в каждой зоне, от центра наружу
    swirl_deg: float        # B: закрутка луча от диска до втулки; знак — направление

    @property
    def r_out(self): return (self.hole_d - 2 * GLUE_GAP) / 2

    @property
    def r_in(self): return self.r_out - SLEEVE_WALL

    @property
    def r_fl(self): return self.flange_d / 2

    @property
    def r_hub(self): return self.hub_d / 2

    # Внешняя щель заходит на 0,4 мм под стенку втулки: если её край совпадёт
    # со стенкой точно, булевы операции дают касающиеся грани и сетка не watertight.
    @property
    def slot_r_max(self): return self.r_in + 0.4


SIZES = {
    # Втулка 13 мм: до рамки вентилятора остаётся 3 мм. Диск Ø40 прячется перед мотором P14 (Ø50).
    "140": Size(hole_d=140.0, sleeve_depth=13.0, flange_d=164.0, hub_d=40.0,
                rings=6, bridge_step=30.0,
                swirl_rings=(34.0, 51.0), swirl_spokes=(18, 27, 36), swirl_deg=31.5),
    # Мотора за решёткой нет, поэтому диск маленький. Втулка 10 мм оставляет место кольцу фильтра.
    "60": Size(hole_d=60.0, sleeve_depth=10.0, flange_d=72.0, hub_d=10.0,
               rings=3, bridge_step=22.0,
               swirl_rings=(16.0,), swirl_spokes=(10, 16), swirl_deg=31.5),
}

# --- Прижимное кольцо фильтра (только для 60) -------------------------------
RING_FIT_GAP = 0.15     # зазор на сторону между кольцом и втулкой решётки: посадка с натягом от печати
RING_WALL = 1.6         # стенка кольца
RING_FLANGE_W = 4.0     # насколько фланец кольца выходит за отверстие на внутренней стороне дверцы
RING_FLANGE_T = 2.0     # толщина фланца кольца
MESH_ROOM = 0.6         # место под сетку между торцом кольца и решёткой
# ---------------------------------------------------------------------------


def disk(s: Size) -> Manifold:
    """Сплошной диск фланца с фаской по лицевой кромке."""
    r = s.r_fl
    profile = [(0, 0), (r - CHAMFER, 0), (r, CHAMFER), (r, FLANGE_T), (0, FLANGE_T)]
    return Manifold.revolve(CrossSection([profile]), circular_segments=SEGMENTS)


def sleeve(s: Size) -> Manifold:
    """Втулка; начинается чуть ниже верха решётки, чтобы тела перекрывались, а не касались."""
    z0, top = FLANGE_T - 0.1, FLANGE_T + s.sleeve_depth
    profile = [(s.r_in, z0), (s.r_out, z0), (s.r_out, top), (s.r_in, top)]
    return Manifold.revolve(CrossSection([profile]), circular_segments=SEGMENTS)


def chamfered_cut(openings: CrossSection) -> Manifold:
    """Тело выреза щелей с фаской 45° по кромкам на обеих сторонах решётки.

    Каждая щель — отдельная призма: на лицевых сторонах её контур раздвинут на
    RIB_CHAMFER по биссектрисам углов, в толще пластины он равен самой щели.
    """
    c = RIB_CHAMFER
    if c <= 0:
        return Manifold.extrude(openings, FLANGE_T + 2).translate((0, 0, -1))
    layers = [(-1, c), (0, c), (c, 0), (FLANGE_T - c, 0), (FLANGE_T, c), (FLANGE_T + 1, c)]
    prisms = [loft(np.asarray(part.to_polygons()[0]), layers) for part in openings.decompose()]
    return Manifold.compose(prisms)


def loft(poly: np.ndarray, layers) -> Manifold:
    """Призма по контуру poly (против часовой стрелки) через слои (z, отступ наружу)."""
    n = len(poly)
    edge = np.roll(poly, -1, axis=0) - poly
    normal = np.stack([edge[:, 1], -edge[:, 0]], axis=1)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    prev = np.roll(normal, 1, axis=0)
    miter = (normal + prev) / (1 + np.sum(normal * prev, axis=1, keepdims=True))

    verts = np.vstack([np.column_stack([poly + miter * d, np.full(n, z)]) for z, d in layers])
    j = np.arange(n)
    tris = []
    for i in range(len(layers) - 1):
        a, b = i * n + j, i * n + (j + 1) % n
        top_a, top_b = a + n, b + n
        tris += [np.stack([a, b, top_b], 1), np.stack([a, top_b, top_a], 1)]
    cap = triangulate([poly])
    tris += [cap[:, ::-1], cap + (len(layers) - 1) * n]
    mesh = Mesh(vert_properties=verts.astype(np.float32), tri_verts=np.vstack(tris).astype(np.uint32))
    return Manifold(mesh)


def slots_rings(s: Size) -> CrossSection:
    """Кольцевые щели, разрезанные перемычками в шахматном порядке."""
    w = (s.slot_r_max - s.r_hub - (s.rings - 1) * RIB) / s.rings
    out = CrossSection()
    prev = np.array([])
    for i in range(s.rings):
        r0 = s.r_hub + i * (w + RIB)
        r1 = r0 + w
        ring = (CrossSection.circle(r1, SEGMENTS) - CrossSection.circle(r0, SEGMENTS))
        n = max(3, round(2 * math.pi * (r0 + r1) / 2 / s.bridge_step))
        angles = stagger(n, prev)
        bar = CrossSection.square((r1 + 2, RIB)).translate((0, -RIB / 2))
        for a in angles:
            ring = ring - bar.rotate(a)
        out = out + ring
        prev = angles
    return out


def stagger(n: int, prev: np.ndarray) -> np.ndarray:
    """Углы n перемычек, повёрнутые как можно дальше от перемычек соседнего кольца."""
    step = 360.0 / n
    if prev.size == 0:
        return np.arange(n) * step + 90.0

    def clearance(base):
        a = base + np.arange(n) * step
        diff = np.abs((a[:, None] - prev[None, :] + 180) % 360 - 180)
        return diff.min()

    best = max(np.linspace(0, step, 181, endpoint=False), key=clearance)
    return best + np.arange(n) * step


def slots_swirl(s: Size) -> CrossSection:
    """Кольцевой проём, из которого вычтены изогнутые лучи и кольца жёсткости."""
    out = CrossSection.circle(s.slot_r_max, SEGMENTS) - CrossSection.circle(s.r_hub, SEGMENTS)
    for r in s.swirl_rings:
        out = out - (CrossSection.circle(r + RIB / 2, SEGMENTS) - CrossSection.circle(r - RIB / 2, SEGMENTS))
    bounds = (s.r_hub - 1, *s.swirl_rings, s.slot_r_max + 1)
    for (ra, rb), n in zip(zip(bounds, bounds[1:]), s.swirl_spokes):
        for j in range(n):
            out = out - spoke(s, ra, rb, 360.0 * j / n)
    return out


def spoke(s: Size, ra: float, rb: float, a0: float) -> CrossSection:
    """Луч шириной RIB вдоль спирали от радиуса ra до rb."""
    r = np.linspace(ra, rb, 24)
    a = np.radians(a0 + s.swirl_deg * (r - s.r_hub) / (s.r_in - s.r_hub))
    pts = np.stack([r * np.cos(a), r * np.sin(a)], axis=1)
    tang = np.gradient(pts, axis=0)
    norm = np.stack([-tang[:, 1], tang[:, 0]], axis=1)
    norm /= np.linalg.norm(norm, axis=1, keepdims=True)
    left, right = pts + norm * RIB / 2, pts - norm * RIB / 2
    outline = np.vstack([right, left[::-1]])   # против часовой стрелки, иначе это «дырка»
    return CrossSection([outline.tolist()])


STYLES = {"A": slots_rings, "B": slots_swirl}
FOLDERS = {"A": "A-rings", "B": "B-swirl"}


def build(style: str, s: Size) -> Manifold:
    return disk(s) - chamfered_cut(STYLES[style](s)) + sleeve(s)


def filter_ring(s: Size) -> Manifold:
    """Кольцо вставляется изнутри дверцы в втулку решётки и прижимает к ней сетку.

    Печатается фланцем на стол. Сетку вырезать кругом диаметром ~ внутреннего
    диаметра втулки решётки, она ложится на решётку, кольцо держит её по краю.
    """
    r_out = s.r_in - RING_FIT_GAP
    r_in = r_out - RING_WALL
    r_fl = s.hole_d / 2 + RING_FLANGE_W
    length = BOARD_T - MESH_ROOM            # от внутренней стороны дверцы до решётки
    profile = [(r_in, 0), (r_fl, 0), (r_fl, RING_FLANGE_T), (r_out, RING_FLANGE_T),
               (r_out, length), (r_in, length)]
    return Manifold.revolve(CrossSection([profile]), circular_segments=SEGMENTS)


def open_share(style: str, s: Size) -> float:
    """Доля открытой площади в проёме втулки."""
    area = (STYLES[style](s) ^ CrossSection.circle(s.r_in, SEGMENTS)).area()
    return area / (math.pi * s.r_in ** 2)


def to_trimesh(m: Manifold) -> trimesh.Trimesh:
    mesh = m.to_mesh()
    return trimesh.Trimesh(
        vertices=np.asarray(mesh.vert_properties)[:, :3],
        faces=np.asarray(mesh.tri_verts),
        process=True,
    )


def export_3mf(mesh: trimesh.Trimesh, path: Path, name: str):
    """3MF через lib3mf — эталонную библиотеку консорциума 3MF.
    Экспорт trimesh пишет атрибуты расширения Production, на которых
    lib3mf в строгом режиме падает с «Invalid Attribute in namespace»."""
    w = lib3mf.get_wrapper()
    model = w.CreateModel()
    model.SetUnit(lib3mf.ModelUnit.MilliMeter)
    obj = model.AddMeshObject()
    obj.SetName(name)
    verts = [lib3mf.Position((ctypes.c_float * 3)(*v)) for v in mesh.vertices.tolist()]
    tris = [lib3mf.Triangle((ctypes.c_uint32 * 3)(*f)) for f in mesh.faces.tolist()]
    obj.SetGeometry(verts, tris)
    model.AddBuildItem(obj, w.GetIdentityTransform())
    model.QueryWriter("3mf").WriteToFile(str(path))


def save(m: Manifold, folder: Path, name: str, note: str = ""):
    folder.mkdir(exist_ok=True)
    mesh = to_trimesh(m)
    mesh.export(folder / f"{name}.stl")
    export_3mf(mesh, folder / f"{name}.3mf", name)
    print(f"{name}: watertight={mesh.is_watertight}  volume={mesh.volume / 1000:.1f} см³  "
          f"bounds={mesh.extents.round(2)}{note}")


def main():
    here = Path(__file__).parent
    targets = sys.argv[1:] or [*STYLES, "ring"]
    for style in (t for t in targets if t in STYLES):
        for size, s in SIZES.items():
            save(build(style, s), here / FOLDERS[style], f"grille_{size}_{style}",
                 f"  open={open_share(style, s):.0%}")
    if "ring" in targets:
        save(filter_ring(SIZES["60"]), here / "filter-ring-60", "filter_ring_60")


if __name__ == "__main__":
    main()
