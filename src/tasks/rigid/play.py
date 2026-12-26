"""Показать обученную политику rigid: в окне MuJoCo или в видео mp4.

Окно (на хосте, или в контейнере через сервис viewer – нужен X11):
    uv run python -m tasks.rigid.play
    docker compose run --rm viewer uv run python -m tasks.rigid.play --run stage3 --L 0.5 --v-cmd 1.0

Видео без экрана:
    uv run python -m tasks.rigid.play --run stage3 --video results/rigid/videos/stage3.mp4 --episodes 3

--run     запуск в logs/rigid: путь, полное имя папки или приписка --name из обучения
          (тогда самый свежий запуск с ней); по умолчанию самый свежий запуск вообще
--step    взять чекпоинт после N шагов вместо итоговой модели
--L       длина голени на весь показ; по умолчанию одна случайная из params.L
--v-cmd   заданная скорость; по умолчанию случайная в каждом эпизоде
У flex (tasks.flex.play) ещё --EI, --r, --beta, --f – так же: на весь показ, по умолчанию случайные.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from tasks.rigid.env import PROJECT_ROOT, RigidWalkerEnv, sample_param


def find_run(run: str | None, logs_root: Path) -> Path:
    """Папки запусков называются <дата_время>[_<name>], по имени они сортируются по времени."""
    if run is not None:
        for cand in (Path(run), logs_root / run):
            if (cand / "config.json").exists():
                return cand.resolve()
    runs = sorted(d for d in logs_root.glob("*") if (d / "config.json").exists())
    if run is not None:
        runs = [d for d in runs if d.name.endswith(f"_{run}")]
        if not runs:
            raise SystemExit(f"не найден запуск {run!r} в {logs_root}")
    if not runs:
        raise SystemExit(f"в {logs_root} нет запусков")
    return runs[-1].resolve()


def policy_files(run_dir: Path, step: int | None) -> tuple[Path, Path]:
    if step is None:
        model, norm = run_dir / "model.zip", run_dir / "vecnormalize.pkl"
    else:
        ck = run_dir / "checkpoints"
        model, norm = ck / f"ppo_{step}_steps.zip", ck / f"ppo_vecnormalize_{step}_steps.pkl"
    for f in (model, norm):
        if not f.exists():
            raise SystemExit(f"нет файла: {f}")
    return model, norm


class Policy:
    """PPO + нормировка наблюдений, сохранённая при обучении."""

    def __init__(self, env: RigidWalkerEnv, model_path: Path, norm_path: Path, deterministic: bool):
        self.norm = VecNormalize.load(str(norm_path), DummyVecEnv([lambda: env]))
        self.norm.training = False
        self.norm.norm_reward = False
        self.model = PPO.load(str(model_path), device="cpu")
        self.deterministic = deterministic

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        action, _ = self.model.predict(self.norm.normalize_obs(obs), deterministic=self.deterministic)
        return action


PARAM_FMT = {"EI": "EI={:.0f}", "r": "r={:.2f}", "beta": "β={:.4f}", "f": "f={:+.3f}", "L": "L={:.3f}"}


def print_summary(ep: int, s: dict) -> None:
    status = "упал" if s["fell"] else "без падения"
    shank = " ".join(fmt.format(s[k]) for k, fmt in PARAM_FMT.items() if k in s)
    print(f"эпизод {ep}: {shank} v_cmd={s['v_cmd']:.2f} | {s['duration']:.2f} с, {status} | "
          f"путь {s['distance']:.2f} м, v={s['v']:.2f} м/с, E={s['energy']:.1f} Дж, CoT={s['cot']:.3f}")


def play_viewer(env: RigidWalkerEnv, policy: Policy, options: dict, episodes: int | None, seed: int) -> None:
    import mujoco.viewer

    viewer, model_in_viewer, ep = None, None, 0
    try:
        while episodes is None or ep < episodes:
            obs, _ = env.reset(seed=seed + ep, options=options)
            if env.model is not model_in_viewer:          # новая модель после смены параметров голени
                if viewer is not None:
                    viewer.close()
                viewer = mujoco.viewer.launch_passive(env.model, env.data)
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                viewer.cam.trackbodyid = env.model.body(env.cfg["model"]["torso_body"]).id
                viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 3.0, 90.0, -10.0
                model_in_viewer = env.model
            while viewer.is_running():
                t0 = time.perf_counter()
                obs, _, term, trunc, info = env.step(policy(obs))
                viewer.sync()
                if term or trunc:
                    print_summary(ep, info["episode_summary"])
                    time.sleep(1.0)
                    break
                time.sleep(max(0.0, env.dt - (time.perf_counter() - t0)))   # реальное время
            if not viewer.is_running():
                break
            ep += 1
    finally:
        if viewer is not None:
            viewer.close()


def play_video(env: RigidWalkerEnv, policy: Policy, options: dict, episodes: int, seed: int,
               path: Path, fps_target: float = 30.0) -> None:
    import imageio.v2 as imageio

    every = max(1, round(1.0 / (env.dt * fps_target)))   # кадр через каждые every шагов управления
    fps = 1.0 / (env.dt * every)
    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(str(path), fps=fps, macro_block_size=1) as writer:
        for ep in range(episodes):
            obs, _ = env.reset(seed=seed + ep, options=options)
            writer.append_data(env.render())
            k = 0
            while True:
                obs, _, term, trunc, info = env.step(policy(obs))
                k += 1
                if k % every == 0:
                    writer.append_data(env.render())
                if term or trunc:
                    print_summary(ep, info["episode_summary"])
                    break
    print(f"видео: {path} ({fps:.1f} кадров/с)")


def main(env_cls: type[RigidWalkerEnv] = RigidWalkerEnv, task: str = "rigid", doc: str = __doc__) -> None:
    """Общее для всех задач: tasks.flex.play вызывает с FlexWalkerEnv и task = "flex"."""
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help=f"путь, имя папки в logs/{task} или приписка --name")
    ap.add_argument("--step", type=int, help="номер чекпоинта (шаги)")
    ap.add_argument("--L", type=float, help="длина голени, м")
    if "EI" in env_cls.PARAM_NAMES:
        ap.add_argument("--EI", type=float, help="жёсткость на изгиб, Н·м²")
        ap.add_argument("--r", type=float, help="жёсткость нижнего узла / верхнего")
        ap.add_argument("--beta", type=float, help="демпфирование, с")
        ap.add_argument("--f", type=float, help="стрела изгиба, м, плюс = вперёд")
        ap.add_argument("--rigid", action="store_true", help="робот с жёсткими голенями (model.rigid_shank)")
    ap.add_argument("--v-cmd", type=float, help="заданная скорость, м/с")
    ap.add_argument("--episodes", type=int, help="сколько эпизодов; в окне по умолчанию без конца")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stochastic", action="store_true", help="действия со случайностью, как при обучении")
    ap.add_argument("--video", type=Path, help="записать mp4 вместо окна")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    args = ap.parse_args()

    run_dir = find_run(args.run, PROJECT_ROOT / "logs" / task)
    cfg = json.loads((run_dir / "config.json").read_text())    # конфиг именно этого обучения
    cfg.pop("_dir", None)          # старые запуски хранили путь той машины, где шло обучение
    model_path, norm_path = policy_files(run_dir, args.step)
    print(f"политика: {model_path}")

    env = env_cls(cfg, render_mode="rgb_array" if args.video else None,
                         width=args.width, height=args.height)
    policy = Policy(env, model_path, norm_path, deterministic=not args.stochastic)

    rng = np.random.default_rng(args.seed)
    # Параметры голени одни на весь показ, иначе модель (и окно) менялась бы каждый эпизод
    options = {k: getattr(args, k) if getattr(args, k) is not None else sample_param(k, cfg["params"], rng)
               for k in env_cls.PARAM_NAMES}
    if getattr(args, "rigid", False):
        if any(getattr(args, k) is not None for k in ("EI", "r", "beta", "f")):
            raise SystemExit("--rigid задаёт EI, r, beta, f сам, вместе с ними не указывать")
        if "rigid_shank" not in cfg["model"]:
            raise SystemExit("этот запуск обучен без жёстких голеней (нет model.rigid_shank)")
        options = {"rigid": True, "L": options["L"]}
    if args.v_cmd is not None:
        options["v_cmd"] = args.v_cmd

    if args.video:
        play_video(env, policy, options, args.episodes or 1, args.seed, args.video)
    else:
        play_viewer(env, policy, options, args.episodes, args.seed)
    env.close()


if __name__ == "__main__":
    main()
