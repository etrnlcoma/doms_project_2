"""Испытания обученной политики: метрики раздела 6 PROJECT_SPEC.md и параллельный запуск.

Испытание – warmup с разгона (в метрики не входит) и measure с измерения.
Успех – робот не упал за всё время и прошёл вперёд. Начальная поза и фаза шага зависят только
от seed, поэтому у всех вариантов голени с одним seed начальные условия одинаковые.
"""
from __future__ import annotations

import copy
import csv
import json
import math
import multiprocessing as mp
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np

from tasks.rigid.env import G

VARS = ("EI", "r", "beta", "f", "L", "v_cmd")          # 6 переменных поиска, раздел 3
KEY = ("kind", *VARS, "seed")                          # по ним испытание узнаётся в журнале
METRICS = ("success", "duration", "E", "distance", "v", "CoT", "torque_rms", "compression", "penetration")

_env = _policy = _trial = None                         # свои у каждого процесса


def _init_worker(run_dir: str, step: int | None, trial: dict) -> None:
    global _env, _policy, _trial
    signal.signal(signal.SIGINT, signal.SIG_IGN)       # Ctrl+C обрабатывает главный процесс
    import torch
    torch.set_num_threads(1)
    from tasks.flex.env import FlexWalkerEnv
    from tasks.rigid.play import Policy, policy_files

    cfg = json.loads((Path(run_dir) / "config.json").read_text())
    cfg.pop("_dir", None)
    cfg = copy.deepcopy(cfg)
    cfg["sim"]["episode_seconds"] = trial["warmup_seconds"] + trial["measure_seconds"]
    _env, _trial = FlexWalkerEnv(cfg), trial
    _policy = Policy(_env, *policy_files(Path(run_dir), step), deterministic=True)


def _run_trial(job: dict) -> dict:
    """Одно испытание. job – поля KEY; для kind = "rigid" из параметров голени важна только L."""
    env = _env
    options = ({"rigid": True, "L": job["L"], "v_cmd": job["v_cmd"]} if job["kind"] == "rigid"
               else {k: job[k] for k in VARS})
    obs, _ = env.reset(seed=job["seed"], options=options)
    k_warm = round(_trial["warmup_seconds"] / env.dt)
    foot_r, L = env.cfg["model"]["foot_radius"], env._params["L"]
    first = np.array([env.model.flex_vertadr[i] for i in env._flex])       # верхний узел голени = колено
    k, energy, tau2, x0, n = 0, 0.0, 0.0, 0.0, 0
    chord_min, depth = L, 0.0
    while True:
        obs, _, term, trunc, info = env.step(_policy(obs))
        k += 1
        if k == k_warm:
            x0 = info["x"]
        elif k > k_warm and not term:
            n += 1
            energy += info["energy_step"]
            tau2 += float(np.mean(env.data.qfrc_actuator[env._dof_act] ** 2))
            knee, foot = env.data.flexvert_xpos[first], env._feet_xpos()
            chord_min = min(chord_min, float(np.linalg.norm(foot - knee, axis=1).min()))
            depth = max(depth, -env._lowest_point())
        if term or trunc:
            break
    distance = info["x"] - x0 if n else 0.0
    success = not term and distance > 0
    return {**job, "success": int(success), "duration": k * env.dt, "E": energy, "distance": distance,
            "v": distance / (n * env.dt) if n else 0.0,
            "CoT": energy / (env.mass * G * distance) if success else math.nan,
            "torque_rms": math.sqrt(tau2 / n) if n else math.nan,
            "compression": 1.0 - chord_min / L,         # наибольшее укорочение колено – стопа, доля L
            "penetration": depth}                      # наибольший уход голени в пол, м: контроль ошибок расчёта


def make_job(kind: str, params: dict, seed: int) -> dict:
    """У жёсткого робота EI, r, beta, f не варьируются – в журнале пусто (nan)."""
    return {"kind": kind, "seed": int(seed),
            **{k: float(params[k]) if kind == "flex" or k in ("L", "v_cmd") else math.nan for k in VARS}}


def job_key(row: dict) -> tuple:
    return tuple(None if isinstance(row[k], float) and math.isnan(row[k]) else row[k] for k in KEY)


class TrialRunner:
    """Пул процессов и журнал trials.csv. Уже посчитанные испытания берутся из журнала,
    поэтому прерванный расчёт продолжается с того же места."""

    def __init__(self, run_dir: Path, step: int | None, trial: dict, workers: int = 0,
                 log_path: Path | None = None, tags: dict | None = None):
        self.done: dict[tuple, dict] = {}
        self.tags = tags or {}
        self._file = None
        if log_path is not None:
            fields = [*KEY, *METRICS, *self.tags]
            if log_path.exists():
                self._load(log_path)
                self._file = open(log_path, "a", newline="")
                self._csv = csv.DictWriter(self._file, fields)
            else:
                self._file = open(log_path, "w", newline="")
                self._csv = csv.DictWriter(self._file, fields)
                self._csv.writeheader()
        os.environ["OMP_NUM_THREADS"] = "1"            # наследуют процессы пула
        n = workers or max(1, (os.cpu_count() or 2) - 2)
        self.pool = mp.get_context("spawn").Pool(n, _init_worker, (str(run_dir), step, trial))

    def _load(self, path: Path) -> None:
        # Последняя строка без перевода строки оборвана при остановке: убрать, иначе к ней приклеится новая
        data = path.read_bytes()
        whole = data[:data.rfind(b"\n") + 1]
        if len(whole) < len(data):
            path.write_bytes(whole)
        with open(path, newline="") as fh:
            for row in csv.DictReader(fh):
                r = {"kind": row["kind"], "seed": int(row["seed"]), "success": int(row["success"]),
                     **{k: float(row[k]) for k in (*VARS, *METRICS) if k != "success"}}
                self.done[job_key(r)] = r

    def run(self, jobs: list[dict], title: str = "") -> list[dict]:
        """Результаты в порядке jobs."""
        todo = list({job_key(j): j for j in jobs if job_key(j) not in self.done}.values())
        t0, last = time.time(), 0.0
        for i, row in enumerate(self.pool.imap_unordered(_run_trial, todo), 1):
            self.done[job_key(row)] = row
            if self._file:
                self._csv.writerow({**row, **self.tags})
                self._file.flush()
            if title and sys.stderr.isatty() and time.time() - last > 1:
                last = time.time()
                print(f"\r{title}: {i}/{len(todo)}, {last - t0:.0f} с", end="", file=sys.stderr, flush=True)
        if title:
            print(f"\r{title}: {len(jobs)} испытаний, из них новых {len(todo)}, {time.time() - t0:.0f} с", flush=True)
        return [self.done[job_key(j)] for j in jobs]

    def evaluate(self, variants: list[tuple[str, dict]], seeds, title: str = "") -> list[dict]:
        """Каждый вариант (kind, params) на всех seeds → средние по вариантам."""
        seeds = list(seeds)
        rows = self.run([make_job(kind, p, s) for kind, p in variants for s in seeds], title)
        return [summarize(rows[i * len(seeds):(i + 1) * len(seeds)]) for i in range(len(variants))]

    def close(self) -> None:
        self.pool.terminate()
        self.pool.join()
        if self._file:
            self._file.close()


def summarize(rows: list[dict]) -> dict:
    """Доля успешных и средние по успешным испытаниям одного варианта."""
    ok = [r for r in rows if r["success"]]
    out = {"kind": rows[0]["kind"], **{k: rows[0][k] for k in VARS},
           "trials": len(rows), "success": len(ok) / len(rows)}
    for k in ("CoT", "v", "torque_rms", "compression", "penetration"):
        x = [r[k] for r in ok]
        out[k] = float(np.mean(x)) if x else math.nan
    for k in ("CoT", "v"):
        x = [r[k] for r in ok]
        out[f"{k}_std"] = float(np.std(x, ddof=1)) if len(x) > 1 else math.nan
    return out
