"""Среда Gymnasium для задачи rigid: плоский двуногий робот с жёсткими голенями.

PROJECT_SPEC.md, разделы 5 и 6. Длина голени L случайна в каждом эпизоде, поэтому
модель пересобирается через MjSpec из scene.xml (около 1 мс). Все числа – из config.toml.

    env = RigidWalkerEnv()                                  # конфиг рядом с этим файлом
    obs, info = env.reset(seed=0)                           # L и v_cmd случайны
    obs, info = env.reset(options={"L": 0.5, "v_cmd": 1.0}) # или заданы явно
"""
from __future__ import annotations

import math
import tomllib
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

TASK_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TASK_DIR.parents[2]
CONFIG_PATH = TASK_DIR / "config.toml"
G = 9.81
SHANK_PARAMS = ("EI", "r", "beta", "f", "L")       # порядок в наблюдении, раздел 5.3
REWARD_TERMS = ("velocity", "alive", "gait", "lead", "energy", "tilt", "smoothness", "fall")


def load_config(path: str | Path = CONFIG_PATH, overrides=()) -> dict:
    """Читает TOML. overrides: строки вида 'params.L=[0.5, 0.5]', значение в синтаксисе TOML."""
    path = Path(path).resolve()
    with open(path, "rb") as fh:
        cfg = tomllib.load(fh)
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"ожидается KEY=VALUE: {item!r}")
        *parents, leaf = key.strip().split(".")
        node = cfg
        for k in parents:
            node = node[k]
        if leaf not in node:
            raise KeyError(f"нет такого ключа в конфиге: {key.strip()}")
        node[leaf] = tomllib.loads(f"v = {value.strip()}")["v"]
    cfg["_dir"] = str(path.parent)
    return cfg


def normalize_param(name: str, value: float, bounds: dict) -> float:
    """Параметр в [-1, 1] по полному диапазону из [params.bounds]."""
    lo, hi = bounds[name]
    if name in bounds.get("log_scale", ()):
        value, lo, hi = math.log(value), math.log(lo), math.log(hi)
    return 2.0 * (value - lo) / (hi - lo) - 1.0


class RigidWalkerEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 125}

    def __init__(self, cfg: dict | None = None, render_mode: str | None = None,
                 width: int = 640, height: int = 480):
        self.cfg = cfg if cfg is not None else load_config()
        c = self.cfg
        if c["task"]["kind"] != "rigid":
            raise ValueError(f"эта среда только для kind = 'rigid', в конфиге {c['task']['kind']!r}")
        if render_mode not in (None, *self.metadata["render_modes"]):
            raise ValueError(f"render_mode: {render_mode!r}")
        self.render_mode = render_mode
        self._width, self._height = width, height

        self._spec = mujoco.MjSpec.from_file(str(Path(c["_dir"]) / c["task"]["scene"]))
        vg = self._spec.visual.global_            # внеэкранный буфер не меньше кадра (по умолчанию 640×480)
        vg.offwidth, vg.offheight = max(vg.offwidth, width), max(vg.offheight, height)
        ts = c["sim"]["timestep"]
        if abs(self._spec.option.timestep - ts) > 1e-12:
            raise ValueError(f"timestep: в scene.xml {self._spec.option.timestep}, в конфиге {ts}")
        self.timestep = ts
        self.frame_skip = c["sim"]["frame_skip"]
        self.dt = ts * self.frame_skip
        self.max_steps = round(c["sim"]["episode_seconds"] / self.dt)
        self.metadata = {**self.metadata, "render_fps": round(1.0 / self.dt)}

        n_act = len(c["model"]["actuators"])
        self.action_space = gym.spaces.Box(-1.0, 1.0, (n_act,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (c["observation"]["size"],), np.float32)

        # Вес энергии меняет обучение (раздел 5.4). По умолчанию – итоговый, для проверки.
        self.energy_weight = c["reward"]["weights"]["energy"]

        # Расписание шагов: без секции [gait] выключено (и в наблюдении нет фазы)
        self.gait = c.get("gait")
        self._phase0 = 0.0

        self.model: mujoco.MjModel | None = None
        self.data: mujoco.MjData | None = None
        self._L: float | None = None
        self._renderer = None

    # ------------------------------------------------------------------ модель

    def _build(self, L: float) -> None:
        """Пересобрать модель под длину голени L. Если L не изменилась, оставить прежнюю."""
        if self.model is not None and L == self._L:
            return
        mc, s = self.cfg["model"], self._spec
        for shank, foot in zip(mc["shanks"], mc["feet"]):
            g = s.geom(shank)
            g.fromto = [0, 0, 0, 0, 0, -L]
            g.mass = mc["shank_mass_per_length"] * L
            s.geom(foot).pos = [0, 0, -L]
        h0 = mc["torso_half_length"] + mc["thigh_length"] + L + mc["foot_radius"]
        s.body(mc["torso_body"]).pos = [0, 0, h0]
        s.joint(mc["root_joints"][1]).ref = h0

        m = s.compile()
        self.model, self.data, self._L, self.h0 = m, mujoco.MjData(m), L, h0
        self.mass = float(m.body_subtreemass[0])

        acts = [m.actuator(n).id for n in mc["actuators"]]
        if acts != list(range(m.nu)):
            raise ValueError("порядок actuators в конфиге не совпадает с model.xml")
        joints = [m.joint(n) for n in mc["joints"]]
        self._qpos_act = np.array([m.jnt_qposadr[j.id] for j in joints])
        self._dof_act = np.array([m.jnt_dofadr[j.id] for j in joints])
        rx, rz, ry = (m.joint(n) for n in mc["root_joints"])
        self._qx, self._qz, self._qpitch = (int(m.jnt_qposadr[j.id]) for j in (rx, rz, ry))
        self._vx, self._vz, self._vpitch = (int(m.jnt_dofadr[j.id]) for j in (rx, rz, ry))
        self._torso = m.body(mc["torso_body"]).id
        self._pelvis = m.body(mc["pelvis_body"]).id
        self._feet = np.array([m.geom(n).id for n in mc["feet"]])
        self._floor = m.geom(mc["floor_geom"]).id

        if self._renderer is not None:       # рендерер привязан к старой модели
            self._renderer.close()
            self._renderer = None

    # ------------------------------------------------------------------ gym API

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        rng, p, r = self.np_random, self.cfg["params"], self.cfg["reset"]

        L = float(options["L"]) if "L" in options else float(rng.uniform(*p["L"]))
        self.v_cmd = float(options["v_cmd"]) if "v_cmd" in options else float(rng.uniform(*p["v_cmd"]))
        self._build(L)
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)

        # Поза «чуть согнут» и шум (раздел 5.6). qpos0 уже содержит h0 по rootz.
        d.qpos[self._qpos_act[0::2]] = r["hip"]
        d.qpos[self._qpos_act[1::2]] = r["knee"]
        noisy = np.r_[self._qpitch, self._qpos_act]
        d.qpos[noisy] += rng.uniform(-r["qpos_noise"], r["qpos_noise"], noisy.size)
        d.qvel[:] = rng.uniform(-r["qvel_noise"], r["qvel_noise"], m.nv)
        if r["place_on_ground"]:              # нижняя стопа касается пола
            mujoco.mj_kinematics(m, d)
            lowest = d.geom_xpos[self._feet, 2].min() - self.cfg["model"]["foot_radius"]
            d.qpos[self._qz] -= lowest
        mujoco.mj_forward(m, d)

        self._prev_action = np.zeros(self.action_space.shape, np.float64)
        self._steps = 0
        self._x0 = float(d.qpos[self._qx])
        self._energy = 0.0
        self._terms_sum = dict.fromkeys(REWARD_TERMS, 0.0)
        self._phase0 = float(rng.uniform(0.0, 1.0)) if self.gait else 0.0

        obs = self._obs()
        assert obs.shape == self.observation_space.shape, obs.shape
        return obs, {"L": L, "v_cmd": self.v_cmd, "h0": self.h0, "mass": self.mass}

    def step(self, action):
        m, d, c = self.model, self.data, self.cfg
        a = np.clip(np.asarray(action, np.float64), -1.0, 1.0)
        d.ctrl[:] = a

        # Энергия на каждом шаге физики (раздел 6): Σ max(0, τ·ω)·dt
        energy_step = 0.0
        for _ in range(self.frame_skip):
            mujoco.mj_step(m, d)
            power = d.qfrc_actuator[self._dof_act] * d.qvel[self._dof_act]
            energy_step += float(np.maximum(power, 0.0).sum()) * self.timestep
        self._energy += energy_step
        self._steps += 1

        # Неустойчивость расчёта – тоже падение. MuJoCo сам сбрасывает данные при плохом qacc.
        diverged = (not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all()
                    or d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0)
        z = float(d.xpos[self._torso, 2])
        pitch = float(d.qpos[self._qpitch])
        vx = float(d.qvel[self._vx])
        t = c["termination"]
        fell = diverged or z < t["min_height_ratio"] * self.h0 or abs(pitch) > t["max_tilt"]

        # Награда (раздел 5.4)
        w = c["reward"]["weights"]
        p_plus = energy_step / self.dt        # средняя положительная мощность за шаг управления
        contact = self._feet_contact()
        terms = {
            # вогнутая по vx: раскачивание на месте не выгоднее ровного хода (см. config.toml)
            "velocity": w["velocity"] * (1.0 - abs(vx - self.v_cmd) / self.v_cmd),
            "alive": 0.0 if fell else w["alive"],
            # доля ног, чьё касание пола совпадает с расписанием
            "gait": w["gait"] * float(np.mean(contact == self.expected_contact())) if self.gait else 0.0,
            # переносная нога выходит вперёд опорной (ведущая нога чередуется)
            "lead": w.get("lead", 0.0) * self.lead_score() if self.gait else 0.0,
            "energy": self.energy_weight * p_plus / (self.mass * G * self.v_cmd),
            "tilt": w["tilt"] * pitch ** 2,
            "smoothness": w["smoothness"] * float(np.sum((a - self._prev_action) ** 2)),
            "fall": w["fall"] if fell else 0.0,
        }
        reward = float(sum(terms.values()))
        for k, v in terms.items():
            self._terms_sum[k] += v
        self._prev_action = a

        terminated = fell
        truncated = (not terminated) and self._steps >= self.max_steps
        obs = np.zeros(self.observation_space.shape, np.float32) if diverged else self._obs()

        x = float(d.qpos[self._qx])
        info = {"x": x, "vx": vx, "power": p_plus, "energy_step": energy_step,
                "fell": fell, "diverged": diverged, "contact": contact, "phase": self.phase()}
        if terminated or truncated:
            info["episode_summary"] = self._summary(x, fell, diverged)
        return obs, reward, terminated, truncated, info

    def _summary(self, x: float, fell: bool, diverged: bool) -> dict:
        """Итог эпизода для журнала обучения. Метрики испытаний с разгоном 2 с считает evaluate."""
        duration = self._steps * self.dt
        distance = x - self._x0
        cot = self._energy / (self.mass * G * distance) if distance > 0 else float("nan")
        out = {"L": self._L, "v_cmd": self.v_cmd, "duration": duration, "distance": distance,
               "v": distance / duration, "energy": self._energy, "cot": cot,
               "fell": float(fell), "diverged": float(diverged), "energy_weight": self.energy_weight}
        out.update({f"reward_{k}": s / self._steps for k, s in self._terms_sum.items()})
        return out

    # ------------------------------------------------------------------ расписание шагов

    def phase(self) -> float:
        """Фаза цикла походки в [0, 1). Цикл = шаг правой + шаг левой, длится gait.period с."""
        if not self.gait:
            return 0.0
        return (self._phase0 + self._steps * self.dt / self.gait["period"]) % 1.0

    def expected_contact(self) -> np.ndarray:
        """Какая стопа должна стоять на полу: правая в первой половине цикла, левая во второй.
        Порядок как в model.feet: [правая, левая]."""
        right = self.phase() < 0.5
        return np.array([right, not right], dtype=float)

    def lead_score(self) -> float:
        """Насколько переносная нога идёт по расписанию относительно опорной, от 0 до 1.

        dx = x переносной стопы − x опорной. За полушаг dx должно пройти от −ℓ до +ℓ линейно:
        нога начинает сзади и ставится впереди. ℓ = v_cmd · period / 2 – длина шага,
        которую задают скорость и расписание. Оценка 1 − |dx − цель| / ℓ, не ниже 0.
        """
        phase = self.phase()
        stance = 0 if phase < 0.5 else 1             # индекс в model.feet: 0 правая, 1 левая
        swing = 1 - stance
        psi = (2.0 * phase) % 1.0                    # доля пройденного полушага
        ell = self.v_cmd * self.gait["period"] / 2.0
        x = self.data.geom_xpos[self._feet, 0]
        target = ell * (2.0 * psi - 1.0)
        return 1.0 - min(1.0, abs((x[swing] - x[stance]) - target) / ell)

    # ------------------------------------------------------------------ наблюдение

    def _feet_contact(self) -> np.ndarray:
        d = self.data
        out = np.zeros(len(self._feet))
        if d.ncon:
            g = d.contact.geom[: d.ncon]
            for i, f in enumerate(self._feet):
                out[i] = np.any(((g[:, 0] == self._floor) & (g[:, 1] == f))
                                | ((g[:, 1] == self._floor) & (g[:, 0] == f)))
        return out

    def _obs(self) -> np.ndarray:
        """Состав и порядок – раздел 5.3 и [observation] в конфиге: 29 чисел, с расписанием шагов 31."""
        d = self.data
        bounds = self.cfg["params"]["bounds"]
        pelvis = d.xpos[self._pelvis, [0, 2]]
        feet_rel = (d.geom_xpos[self._feet][:, [0, 2]] - pelvis).ravel()
        # У rigid EI, r, beta, f нет: нули (раздел 5.3)
        shank = [normalize_param("L", self._L, bounds) if k == "L" else 0.0 for k in SHANK_PARAMS]
        return np.concatenate([
            [d.xpos[self._torso, 2], d.qpos[self._qpitch]],
            [d.qvel[self._vx], d.qvel[self._vz], d.qvel[self._vpitch]],
            d.qpos[self._qpos_act],
            d.qvel[self._dof_act],
            feet_rel,
            self._feet_contact(),
            self._prev_action,
            [normalize_param("v_cmd", self.v_cmd, bounds)],
            shank,
            self._phase_obs(),
        ]).astype(np.float32)

    def _phase_obs(self) -> list[float]:
        if not self.gait:
            return []
        a = 2.0 * math.pi * self.phase()
        return [math.sin(a), math.cos(a)]

    # ------------------------------------------------------------------ прочее

    def set_energy_weight(self, weight: float) -> None:
        """Вызывается из обучения через VecEnv.env_method (график веса энергии)."""
        self.energy_weight = float(weight)

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, self._height, self._width)
        self._renderer.update_scene(self.data, camera=self.cfg["model"]["camera"])
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
