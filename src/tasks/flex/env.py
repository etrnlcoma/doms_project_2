"""Среда Gymnasium для задачи flex: плоский двуногий робот с гибкими голенями (flexcomp).

PROJECT_SPEC.md, разделы 4.1, 4.2 и 7 (шаг 2). Всё, кроме модели голени, – из RigidWalkerEnv:
награда, наблюдение, расписание шагов и падение у rigid и flex обязаны совпадать.

В каждом эпизоде случайны 5 параметров голени (EI, r, beta, f, L) и v_cmd. Политика видит
их нормированными в [-1, 1] (у rigid на местах EI, r, beta, f нули). Модель собирается заново:
форма дуги, масса, модуль Юнга и демпфирование – в XML (flexcomp разворачивается при разборе,
поэтому через MjSpec его не поменять), r – после компиляции в m.flex_bending (раздел 4.2).

    env = FlexWalkerEnv()
    obs, info = env.reset(seed=0)                                    # всё случайно
    obs, info = env.reset(options={"EI": 133, "r": 1, "beta": 1e-3, "f": 0.05, "L": 0.5, "v_cmd": 1})
    obs, info = env.reset(options={"rigid": True, "L": 0.5, "v_cmd": 1})   # робот с жёсткими голенями

Жёсткий робот – та же модель с голенью model.rigid_shank (прямая, EI = 10000). При обучении
такая голень выпадает в доле params.rigid_fraction эпизодов (раздел 4.4).
"""
from __future__ import annotations

import copy
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from tasks.rigid.env import PROJECT_ROOT, RigidWalkerEnv, load_config  # noqa: F401  (load_config – для train/play)

TASK_DIR = Path(__file__).resolve().parent
CONFIG_PATH = TASK_DIR / "config.toml"
N_NODES = 5                      # упругих узлов изгиба на голень (раздел 4.1)


def inline_includes(path: Path) -> ET.Element:
    """Сцена одним деревом: каждый <include> заменён содержимым файла (пути – от включающего файла)."""
    root = ET.parse(path).getroot()

    def expand(el: ET.Element, base: Path) -> None:
        children = []
        for child in el:
            if child.tag == "include":
                inc = (base / child.get("file")).resolve()
                inc_root = ET.parse(inc).getroot()
                expand(inc_root, inc.parent)
                children.extend(inc_root)          # содержимое <mujoco> включаемого файла
            else:
                expand(child, base)
                children.append(child)
        el[:] = children

    expand(root, path.parent)
    return root


def arc(L: float, f: float, n: int) -> np.ndarray:
    """n точек дуги с хордой L и стрелой f в осях голени (x вперёд, z вверх), от колена к стопе.

    R = (L²/4 + f²) / (2|f|); при |f| < 0,1 мм – прямая (раздел 4.1, приложение А).
    """
    u = np.linspace(0.0, 1.0, n)
    if abs(f) < 1e-4:
        return np.c_[0 * u, -L * u]
    R = (L * L / 4 + f * f) / (2 * abs(f))
    a = math.asin(L / 2 / R)
    t = a * (2 * u - 1)
    return np.c_[math.copysign(1.0, f) * R * (np.cos(t) - math.cos(a)), -(R * np.sin(t) + L / 2)]


def grading(r: float) -> np.ndarray:
    """Множители жёсткости узлов j = 0…4 сверху вниз: r^((j − 2) / 4). Нижний / верхний = r."""
    return r ** ((np.arange(N_NODES) - (N_NODES - 1) / 2) / (N_NODES - 1))


class FlexWalkerEnv(RigidWalkerEnv):
    KIND = "flex"
    PARAM_NAMES = ("EI", "r", "beta", "f", "L")

    def __init__(self, cfg: dict | None = None, render_mode: str | None = None,
                 width: int = 640, height: int = 480):
        super().__init__(cfg if cfg is not None else load_config(CONFIG_PATH), render_mode, width, height)
        self._tree = inline_includes(self._scene_path)

    @classmethod
    def task_dir(cls) -> Path:
        return TASK_DIR

    # ------------------------------------------------------------------ параметры голени

    def _sample_params(self, options: dict) -> dict[str, float]:
        """Жёсткая голень: options["rigid"] или случайно с вероятностью params.rigid_fraction.

        Если в options задан любой из EI, r, beta, f, голень гибкая. L у жёсткой голени случайна.
        """
        fraction = self.cfg["params"].get("rigid_fraction", 0.0)
        if "rigid" in options:
            rigid = bool(options["rigid"])
        elif fraction <= 0.0 or any(k in options for k in ("EI", "r", "beta", "f")):
            rigid = False
        else:
            rigid = bool(self.np_random.random() < fraction)
        self._is_rigid = rigid
        return super()._sample_params({**self.cfg["model"]["rigid_shank"], **options} if rigid else options)

    def _summary(self, x: float, fell: bool, diverged: bool) -> dict:
        return {**super()._summary(x, fell, diverged), "rigid": float(self._is_rigid)}

    # ------------------------------------------------------------------ модель

    def _build(self, params: dict[str, float]) -> None:
        if self.model is not None and params == self._params:
            return
        mc = self.cfg["model"]
        EI, r, beta, f, L = (params[k] for k in self.PARAM_NAMES)
        n = mc["flex_points"]
        radius = mc["foot_radius"]                      # радиус сечения flex = радиус стопы
        points = arc(L, f, n)
        point_str = " ".join(f"{x:.6f} 0 {z:.6f}" for x, z in points)
        young = mc["c_flex"] * EI / (math.pi * radius ** 4 / 4)
        m_total = mc["shank_mass_per_length"] * L + mc["foot_mass"]   # голень + стопа, как у rigid
        h0 = mc["torso_half_length"] + mc["thigh_length"] + L + radius

        root = copy.deepcopy(self._tree)
        bodies = {b.get("name"): b for b in root.iter("body")}
        for body_name, flex_name in zip(mc["shank_bodies"], mc["shanks"]):
            body = bodies[body_name]
            fc = body.find(f"flexcomp[@name='{flex_name}']")
            fc.set("point", point_str)
            fc.set("mass", repr(m_total))
            # Жёсткость контакта с полом. Без ключа – умолчание MuJoCo, как у запусков до 2026-12-26
            fc.find("contact").set("solimp", mc.get("contact_solimp", "0.9 0.95 0.001"))
            el = fc.find("elasticity")
            el.set("young", repr(young))
            el.set("damping", repr(beta))
            # Закреплённые узлы 0 и 1 массы не дают, её несёт шар у колена (приложение А)
            body.find("geom[@type='sphere']").set("mass", repr(2 * m_total / n))
        torso = bodies[mc["torso_body"]]
        torso.set("pos", f"0 0 {h0!r}")
        torso.find(f"joint[@name='{mc['root_joints'][1]}']").set("ref", repr(h0))

        spec = self._prepare_spec(mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode")))
        m = spec.compile()
        # r в XML не задаётся: жёсткости узлов на местах 4 и 8 каждой десятки (раздел 4.2)
        g = grading(r)
        for adr in m.flex_bendingadr:
            if int(m.flex_bending[adr]) != N_NODES:
                raise RuntimeError("формат flex_bending не тот: проверить версию MuJoCo (нужна 4.2.0)")
            for j in range(N_NODES):
                m.flex_bending[adr + 1 + 10 * j + 4] *= g[j]
                m.flex_bending[adr + 1 + 10 * j + 8] *= g[j]
        self._set_model(m, params, h0)

    def _index_feet(self, m: mujoco.MjModel) -> None:
        """Стопа – последний узел flex (отдельного geom у flex нет)."""
        self._flex = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, name)
                               for name in self.cfg["model"]["shanks"]])
        if (self._flex < 0).any():
            raise ValueError(f"нет flex {self.cfg['model']['shanks']} в модели")
        self._foot_vert = m.flex_vertadr[self._flex] + m.flex_vertnum[self._flex] - 1
        self._all_verts = np.concatenate([np.arange(m.flex_vertadr[i], m.flex_vertadr[i] + m.flex_vertnum[i])
                                          for i in self._flex])

    def _feet_xpos(self) -> np.ndarray:
        return self.data.flexvert_xpos[self._foot_vert]

    def _lowest_point(self) -> float:
        """С пола могут касаться все узлы голени, не только стопа."""
        return float(self.data.flexvert_xpos[self._all_verts, 2].min()) - self.cfg["model"]["foot_radius"]

    def _feet_contact(self) -> np.ndarray:
        """Касание пола любой частью голени – у flex с полом сталкивается вся голень."""
        d = self.data
        out = np.zeros(len(self._flex))
        if d.ncon:
            floor = (d.contact.geom[: d.ncon] == self._floor).any(axis=1)
            fl = d.contact.flex[: d.ncon]
            for i, fid in enumerate(self._flex):
                out[i] = np.any(floor & (fl == fid).any(axis=1))
        return out
