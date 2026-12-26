"""Обучение PPO для задачи rigid (PROJECT_SPEC.md, раздел 7, шаг 1).

Запуск из корня проекта, на хосте или в контейнере (docker compose run --rm dev ...):
    uv run python -m tasks.rigid.train
    uv run python -m tasks.rigid.train --seed 1 --name stage3 \\
        --set "params.L=[0.5, 0.5]" --set "params.v_cmd=[1.0, 1.0]"

--set меняет любой ключ конфига, значение в синтаксисе TOML.
--device cuda – обучение на видеокарте (в контейнере – сервис gpu, см. docker-compose.yml).
Каждый запуск пишет в свою папку logs/rigid/<дата_время>[_<name>]/:
    model.zip, vecnormalize.pkl   политика и статистика нормировки наблюдений
    checkpoints/                  промежуточные сохранения
    tb/                           журнал TensorBoard
    config.json                   конфиг с учётом --set
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import time
from collections import deque

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor, VecNormalize

from tasks.rigid.env import CONFIG_PATH, PROJECT_ROOT, SHANK_PARAMS, RigidWalkerEnv, load_config

ACTIVATIONS = {"tanh": torch.nn.Tanh, "relu": torch.nn.ReLU, "elu": torch.nn.ELU}


class EnergyWeightSchedule(BaseCallback):
    """Вес энергии (раздел 5.4): 0, пока робот падает.

    Когда за последние window эпизодов доля без падения достигает success_threshold,
    вес линейно растёт до итогового за ramp_steps шагов. Начало роста запоминается и не откатывается.
    """

    def __init__(self, final: float, success_threshold: float, window: int, ramp_steps: int):
        super().__init__()
        self.final, self.threshold, self.ramp_steps = final, success_threshold, ramp_steps
        self.outcomes: deque[float] = deque(maxlen=window)
        self.start_step: int | None = None

    def success_rate(self) -> float:
        return sum(self.outcomes) / len(self.outcomes) if self.outcomes else 0.0

    def weight(self) -> float:
        if self.start_step is None:
            return 0.0
        return self.final * min(1.0, (self.num_timesteps - self.start_step) / self.ramp_steps)

    def _apply(self) -> None:
        w = self.weight()
        self.training_env.env_method("set_energy_weight", w)
        self.logger.record("train/energy_weight", w)
        self.logger.record("train/success_rate", self.success_rate())

    def _on_training_start(self) -> None:
        self._apply()

    def _on_rollout_start(self) -> None:
        self._apply()

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            summary = info.get("episode_summary")
            if summary is not None:
                self.outcomes.append(1.0 - summary["fell"])
        if (self.start_step is None and len(self.outcomes) == self.outcomes.maxlen
                and self.success_rate() >= self.threshold):
            self.start_step = self.num_timesteps
            print(f"вес энергии начинает расти с шага {self.start_step}")
        return True


class EpisodeStats(BaseCallback):
    """Средние по завершённым эпизодам в TensorBoard: доля падений, скорость, CoT, слагаемые награды."""

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            summary = info.get("episode_summary")
            if summary is None:
                continue
            for k, v in summary.items():
                if k in (*SHANK_PARAMS, "v_cmd", "energy_weight", "rigid") or not math.isfinite(v):
                    continue
                self.logger.record_mean(f"episode/{k}", v)
            v_error = summary["v"] - summary["v_cmd"]
            self.logger.record_mean("episode/v_error", v_error)
            if "rigid" in summary:            # flex: жёсткие и гибкие голени отдельно
                group = "episode_rigid" if summary["rigid"] else "episode_flex"
                for k, v in {**{k: summary[k] for k in ("fell", "v", "cot")}, "v_error": v_error}.items():
                    if math.isfinite(v):
                        self.logger.record_mean(f"{group}/{k}", v)
        return True


def make_vec_env(cfg: dict, env_cls: type[RigidWalkerEnv] = RigidWalkerEnv) -> VecNormalize:
    n = cfg["ppo"]["n_envs"]
    fns = [functools.partial(env_cls, cfg) for _ in range(n)]
    venv = SubprocVecEnv(fns) if n > 1 else DummyVecEnv(fns)
    venv = VecMonitor(venv)
    return VecNormalize(venv, norm_obs=cfg["observation"]["normalize"],
                        norm_reward=cfg["ppo"]["normalize_reward"],
                        clip_obs=cfg["observation"]["clip"], gamma=cfg["ppo"]["gamma"])


def check_params(params: dict) -> None:
    """Диапазоны обучения (L, v_cmd, у flex ещё EI, r, beta, f) не шире params.bounds.

    По bounds они нормируются в [-1, 1] в наблюдении. v_cmd = 8 давал там 9, а сама скорость
    недостижима шагом: при ноге 0,95 м переход на бег ≈ 2,2 м/с (запуск 16-17-46_knees).
    """
    for name in (*SHANK_PARAMS, "v_cmd"):
        if name not in params:
            continue
        lo, hi = params[name]
        b_lo, b_hi = params["bounds"][name]
        if not b_lo <= lo <= hi <= b_hi:
            raise SystemExit(f"params.{name} = [{lo}, {hi}] вне params.bounds.{name} = [{b_lo}, {b_hi}]")
    if not 0.0 <= params.get("rigid_fraction", 0.0) <= 1.0:
        raise SystemExit(f"params.rigid_fraction = {params['rigid_fraction']} вне [0, 1]")


def main(env_cls: type[RigidWalkerEnv] = RigidWalkerEnv, config_path=CONFIG_PATH, doc: str = __doc__) -> None:
    """Общее для всех задач: tasks.flex.train вызывает с FlexWalkerEnv и своим конфигом."""
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(config_path))
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="поменять ключ конфига, например ppo.n_envs=8")
    ap.add_argument("--seed", type=int, help="вместо ppo.seed")
    ap.add_argument("--device", help="вместо ppo.device: cpu, cuda или auto")
    ap.add_argument("--name", help="приписка к временной метке в имени папки запуска")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    if cfg["task"]["kind"] != env_cls.KIND:
        raise SystemExit(f"конфиг для kind = {cfg['task']['kind']!r}, а среда {env_cls.KIND!r}")
    check_params(cfg["params"])
    ppo = cfg["ppo"]
    if args.seed is not None:
        ppo["seed"] = args.seed
    if args.device is not None:
        ppo["device"] = args.device
    seed = ppo["seed"]
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = PROJECT_ROOT / cfg["output"]["logs_dir"] / (f"{stamp}_{args.name}" if args.name else stamp)
    run_dir.mkdir(parents=True)               # временная метка до секунды: папка всегда новая
    # Без _dir: абсолютный путь на хосте и в контейнере разный, сцену play ищет в папке задачи
    saved = {k: v for k, v in cfg.items() if k != "_dir"}
    (run_dir / "config.json").write_text(json.dumps(saved, ensure_ascii=False, indent=2))

    set_random_seed(seed)
    venv = make_vec_env(cfg, env_cls)
    pol = ppo["policy"]
    model = PPO(
        "MlpPolicy", venv,
        learning_rate=ppo["learning_rate"], n_steps=ppo["n_steps"], batch_size=ppo["batch_size"],
        n_epochs=ppo["n_epochs"], gamma=ppo["gamma"], gae_lambda=ppo["gae_lambda"],
        clip_range=ppo["clip_range"], ent_coef=ppo["ent_coef"], vf_coef=ppo["vf_coef"],
        max_grad_norm=ppo["max_grad_norm"],
        policy_kwargs={"net_arch": {"pi": pol["pi"], "vf": pol["vf"]},
                       "activation_fn": ACTIVATIONS[pol["activation"]],
                       "log_std_init": pol["log_std_init"]},
        tensorboard_log=str(run_dir / "tb"), seed=seed, device=ppo["device"], verbose=1,
    )

    total = ppo["total_timesteps"]
    sched = cfg["reward"]["energy_schedule"]
    callbacks = CallbackList([
        EnergyWeightSchedule(cfg["reward"]["weights"]["energy"], sched["success_threshold"],
                             sched["window"], sched["ramp_steps"]),
        EpisodeStats(),
        CheckpointCallback(save_freq=max(1, cfg["output"]["checkpoint_every"] // ppo["n_envs"]),
                           save_path=str(run_dir / "checkpoints"), name_prefix="ppo",
                           save_vecnormalize=True),
    ])

    print(f"запуск: {run_dir}")
    try:
        model.learn(total_timesteps=total, callback=callbacks, tb_log_name="ppo")
    finally:                                   # и при Ctrl+C тоже
        model.save(run_dir / "model.zip")
        venv.save(str(run_dir / "vecnormalize.pkl"))
        venv.close()
        print(f"сохранено: {run_dir}")


if __name__ == "__main__":
    main()
