"""Проверка результата оптимизации отдельными политиками (PROJECT_SPEC.md, раздел 7, шаг 4).

    uv run python -m tasks.verify.run status                  # что обучено, чего не хватает
    uv run python -m tasks.verify.run train                   # обучить недостающие политики по очереди
    uv run python -m tasks.verify.run train --robot flex --seed 0        # только одну, например на другой машине
    uv run python -m tasks.verify.run test --name final       # 180 испытаний, таблицы и график
    uv run python -m tasks.verify.run all                     # train, затем test

2 робота × 3 политики × 2 скорости × 15 испытаний = 180. Роботы – из selected.json задачи optimize.
Все политики обучаются с одним конфигом tasks/flex/config.toml, отличаются только голень и seed.

Обученная политика засчитывается, только если дошла до конца и её конфиг совпадает с нынешним.
Прерванный train можно запустить снова: готовые политики не переобучаются, прерванная начнётся с нуля.

Обучения: logs/verify/<дата_время>_<робот>_s<seed>/. Результат: results/verify/<дата_время>[_<name>]/:
trials.csv (все испытания), policies.csv (средние по политикам), summary.csv (сравнение роботов), verify.png.
"""
from __future__ import annotations

import argparse
import json
import math
import signal
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from tasks.flex.env import CONFIG_PATH as FLEX_CONFIG
from tasks.optimize.run import git_commit
from tasks.optimize.trials import TrialRunner, make_job, summarize
from tasks.rigid.env import PROJECT_ROOT, load_config

CONFIG_PATH = Path(__file__).resolve().parent / "config.toml"
SHANK = ("EI", "r", "beta", "f", "L")


# ---------------------------------------------------------------------- роботы и политики

def load_robots(cfg: dict) -> tuple[dict[str, dict], dict[str, float]]:
    """{имя: вариант из selected.json} и команды скорости {"v_0": …, "v_1": …}."""
    source = PROJECT_ROOT / cfg["robots"]["source"]
    if not source.exists():
        raise SystemExit(f"нет файла {source}: сначала tasks.optimize.run")
    data = json.loads(source.read_text())
    if not data.get("selected"):
        raise SystemExit(f"в {source} нет выбранного варианта")
    robots = {}
    for name, key in cfg["robots"].items():
        if name != "source":
            if not data.get(key):
                raise SystemExit(f"robots.{name}: в {source} нет раздела {key!r}")
            robots[name] = data[key]
    return robots, {"v_0": data["baseline"]["v"], "v_1": data["selected"]["v"]}


def overrides(robot: dict, cfg: dict) -> list[str]:
    """--set для tasks.flex.train: общие правки, затем голень робота."""
    fixed = ("L",) if robot["kind"] == "rigid" else SHANK
    return [*cfg["train"]["set"], f"output.logs_dir='{cfg['train']['logs_dir']}'",
            f"params.rigid_fraction={1.0 if robot['kind'] == 'rigid' else 0.0}",
            *(f"params.{k}=[{robot[k]!r}, {robot[k]!r}]" for k in fixed)]


def comparable(config: dict) -> dict:
    """Конфиг обучения без того, что на результат не влияет или задаётся отдельно (seed, устройство)."""
    c = json.loads(json.dumps(config))
    for k in ("_dir", "output", "eval"):
        c.pop(k, None)
    for k in ("seed", "device"):
        c["ppo"].pop(k, None)
    return c


def trained_steps(run_dir: Path) -> int:
    """Шаги, пройденные политикой. model.zip появляется и у прерванного обучения."""
    try:
        with zipfile.ZipFile(run_dir / "model.zip") as z:
            steps = json.loads(z.read("data"))["num_timesteps"]
        return steps if (run_dir / "vecnormalize.pkl").exists() else 0
    except (OSError, KeyError, zipfile.BadZipFile):
        return 0


def find_policy(name: str, robot: dict, seed: int, cfg: dict) -> tuple[Path | None, str]:
    """Последнее законченное обучение с нынешним конфигом, иначе None и причина."""
    want = load_config(FLEX_CONFIG, overrides(robot, cfg))
    if "init" in cfg["train"]:
        want["init"] = str(Path(cfg["train"]["init"]))     # так же его записывает --init в config.json
    total, reason = want["ppo"]["total_timesteps"], "не обучалась"
    for d in sorted((PROJECT_ROOT / cfg["train"]["logs_dir"]).glob(f"*_{name}_s{seed}"), reverse=True):
        # <дата>_<время>_<робот>_s<seed>: имя робота целиком, а не только его конец
        if "_".join(d.name.split("_")[2:]) != f"{name}_s{seed}" or not (d / "config.json").exists():
            continue
        saved, steps = json.loads((d / "config.json").read_text()), trained_steps(d)
        if saved["ppo"]["seed"] != seed or comparable(saved) != comparable(want):
            why = "обучена с другим конфигом"
        elif steps < total:
            why = "обучается или прервана" + (f" на {steps / 1e6:.1f} млн шагов" if steps else "")
        else:
            return d, f"готова, {steps / 1e6:.1f} млн шагов"
        if reason == "не обучалась":
            reason = f"{d.name}: {why}"
    return None, reason


def status(robots: dict, cfg: dict) -> dict[tuple[str, int], Path | None]:
    found = {}
    for name, robot in robots.items():
        shank = f"жёсткая, L={robot['L']:.3f}" if robot["kind"] == "rigid" else \
            " ".join(f"{k}={robot[k]:.4g}" for k in SHANK)
        print(f"{name}: {shank}")
        for seed in cfg["train"]["seeds"]:
            found[name, seed], reason = find_policy(name, robot, seed, cfg)
            print(f"  seed {seed}: {reason}" + (f" ({found[name, seed].name})" if found[name, seed] else ""))
    sys.stdout.flush()
    return found


# ---------------------------------------------------------------------- обучение

def train(robots: dict, cfg: dict, only_robot: str | None, only_seed: int | None, device: str | None) -> None:
    todo = [(n, s) for (n, s), d in status(robots, cfg).items()
            if d is None and only_robot in (None, n) and only_seed in (None, s)]
    device = device or cfg["train"]["device"]
    if device.startswith("cuda"):
        import torch
        if not torch.cuda.is_available():              # SB3 сам молча перешёл бы на процессор
            print("ВНИМАНИЕ: torch не видит видеокарту, обучение пойдёт на процессоре")
            device = "cpu"
    print(f"обучить: {len(todo)}, устройство {device}", flush=True)
    for i, (name, seed) in enumerate(todo, 1):
        print(f"\n=== {i}/{len(todo)}: {name}, seed {seed} ===", flush=True)
        cmd = [sys.executable, "-m", "tasks.flex.train", "--name", f"{name}_s{seed}", "--seed", str(seed),
               "--device", device]
        if "init" in cfg["train"]:
            cmd += ["--init", cfg["train"]["init"]]
        for item in overrides(robots[name], cfg):
            cmd += ["--set", item]
        # Своя группа процессов: Ctrl+C получает только этот скрипт и передаёт обучению один раз,
        # иначе повторный сигнал мог бы оборвать сохранение модели
        child = subprocess.Popen(cmd, start_new_session=True)
        try:
            code = child.wait()
        except KeyboardInterrupt:
            for s in (signal.SIGINT, signal.SIGTERM):
                signal.signal(s, signal.SIG_IGN)
            child.send_signal(signal.SIGINT)
            child.wait()
            raise SystemExit("\nпрервано. Снова train – готовые политики останутся, эта начнётся с нуля")
        if code:
            raise SystemExit(f"обучение {name}, seed {seed} закончилось с ошибкой {code}")


# ---------------------------------------------------------------------- испытания

def compare(policies: pd.DataFrame) -> pd.DataFrame:
    """Роботы на каждой скорости. Единица счёта – политика: запуски одной политики зависимы (раздел 7, шаг 4).

    Разница с первым роботом и её 95 % интервал – по Уэлчу. Интервал накрывает 0 – разница не доказана.
    """
    from scipy import stats

    rows = []
    for (speed, metric), part in policies.melt(["robot", "train_seed", "speed"], ["CoT", "v"], "metric").dropna() \
            .groupby(["speed", "metric"], sort=False):
        names = list(dict.fromkeys(policies.robot))
        ref = part[part.robot == names[0]].value.to_numpy()
        for name in names:
            x = part[part.robot == name].value.to_numpy()
            row = {"speed": speed, "metric": metric, "robot": name, "policies": len(x),
                   "mean": x.mean() if len(x) else math.nan, "std": x.std(ddof=1) if len(x) > 1 else math.nan}
            if name != names[0] and len(x) and len(ref):
                row["diff_%"] = 100 * (x.mean() / ref.mean() - 1)
                if len(x) > 1 and len(ref) > 1:
                    ci = stats.ttest_ind(x, ref, equal_var=False).confidence_interval(0.95)
                    row["low_%"], row["high_%"] = 100 * ci.low / ref.mean(), 100 * ci.high / ref.mean()
            rows.append(row)
    return pd.DataFrame(rows)


def plot(policies: pd.DataFrame, speeds: dict[str, float], path: Path, start: pd.DataFrame | None = None) -> None:
    """Каждая точка – одна политика, черта – среднее по политикам. start – начальная политика, пустой ромб."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, surface = "#191919", "#666666", "#ffffff"
    names = list(dict.fromkeys(policies.robot))
    colors = dict(zip(["flex", "rigid", "rigid_long"], ["#257de0", "#f47230", "#00b894"]))   # как в optimize
    panels = (("CoT", "CoT, меньше – лучше"), ("v", "измеренная скорость, м/с"), ("success", "доля без падения"))
    fig, axes = plt.subplots(1, len(panels), figsize=(11, 4.4), dpi=150, facecolor=surface)
    width = 0.8 / len(names)
    for ax, (metric, title) in zip(axes, panels):
        ax.set_facecolor(surface)
        for i, name in enumerate(names):
            for j, speed in enumerate(speeds):
                y = policies[(policies.robot == name) & (policies.speed == speed)][metric].to_numpy()
                x = j + (i - (len(names) - 1) / 2) * width
                color = colors.get(name, muted)
                ax.plot(x + np.linspace(-0.25, 0.25, len(y)) * width, y, "o", color=color, ms=8, mec=surface,
                        mew=1.5, label=name if j == 0 else None, clip_on=False, zorder=3)
                if start is not None:
                    y0 = start[(start.robot == name) & (start.speed == speed)][metric]
                    ax.plot([x + 0.4 * width], y0, "D", mfc=surface, mec=color, mew=1.5, ms=7, clip_on=False,
                            zorder=3, label=f"{name} до дообучения" if j == 0 else None)
                if np.isfinite(y).any():
                    ax.plot([x - 0.38 * width, x + 0.38 * width], [np.nanmean(y)] * 2, color=color, lw=2)
        ax.set_xticks(range(len(speeds)), [f"команда {v:.2f} м/с" for v in speeds.values()])
        ax.set_xlim(-0.5, len(speeds) - 0.5)
        ax.set_title(title, color=ink, loc="left", fontsize=10)
        ax.grid(axis="y", color="#e7e7e7", lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=muted, length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    axes[-1].set_ylim(0, 1.05)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=len(labels), frameon=False, labelcolor=ink)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, facecolor=surface)
    plt.close(fig)


def test(robots: dict, speeds: dict[str, float], cfg: dict, label: str | None) -> None:
    found = status(robots, cfg)
    missing = [f"{n} seed {s}" for (n, s), d in found.items() if d is None]
    if missing:
        raise SystemExit(f"не хватает политик: {', '.join(missing)}. Сначала train")
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    out = PROJECT_ROOT / cfg["output"]["results_dir"] / (f"{stamp}_{label}" if label else stamp)
    out.mkdir(parents=True)
    commit = git_commit()
    (out / "config.json").write_text(json.dumps(
        {**cfg, "commit": commit, "speeds": speeds, "robots_used": robots}, ensure_ascii=False, indent=2))

    first, n = cfg["test"]["first_seed"], cfg["test"]["seeds"]
    trials, policies = [], []
    # Дообучение: начальная политика на тех же испытаниях, в сравнение роботов не входит
    start = {(name, "start"): PROJECT_ROOT / cfg["train"]["init"] for name in robots} if "init" in cfg["train"] else {}
    for (name, seed), run_dir in {**found, **start}.items():
        runner = TrialRunner(run_dir, None, cfg["trial"], cfg["output"]["workers"])
        try:
            jobs = [make_job(robots[name]["kind"], {**robots[name], "v_cmd": v}, s)
                    for v in speeds.values() for s in range(first, first + n)]
            rows = runner.run(jobs, f"{name}, политика {seed}")
        finally:
            runner.close()
        for j, speed in enumerate(speeds):
            part = rows[j * n:(j + 1) * n]
            tags = {"robot": name, "train_seed": seed, "speed": speed}
            trials += [{**tags, **r, "policy": run_dir.name, "commit": commit} for r in part]
            policies.append({**tags, **summarize(part), "policy": run_dir.name})
    pd.DataFrame(trials).to_csv(out / "trials.csv", index=False)
    table = pd.DataFrame(policies)
    table.to_csv(out / "policies.csv", index=False)
    trained = table[table.train_seed != "start"]
    result = compare(trained)
    result.to_csv(out / "summary.csv", index=False)
    plot(trained, speeds, out / "verify.png", table[table.train_seed == "start"] if start else None)

    print(f"\nкаждая политика (среднее по {n} испытаниям, CoT и v – по испытаниям без падения):")
    print(table[["robot", "train_seed", "speed", "v_cmd", "success", "v", "CoT"]].round(4).to_string(index=False))
    print("\nроботы (среднее по политикам; diff – разница с первым роботом, low…high – её 95 % интервал):")
    print(result.round(4).to_string(index=False, na_rep=""))
    if start:
        print("Политики обучены от общего начала, поэтому интервал занижен: он показывает только случайность дообучения.")
    print("\nвидео:")
    for name, robot in robots.items():
        shank = f"--rigid --L={robot['L']:.5g}" if robot["kind"] == "rigid" else \
            " ".join(f"--{k}={robot[k]:.5g}" for k in SHANK)
        run = found[name, cfg["train"]["seeds"][0]]
        run = run.relative_to(PROJECT_ROOT) if run.is_relative_to(PROJECT_ROOT) else run
        print(f"  uv run python -m tasks.flex.play --run {run} {shank} --v-cmd={speeds['v_1']:.5g} "
              f"--video {cfg['output']['results_dir']}/{out.name}/{name}.mp4")
    print(f"\nготово: {out}")


def main(config_path: Path = CONFIG_PATH, doc: str = __doc__) -> None:
    """Общее с tasks.finetune: он вызывает со своим конфигом."""
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["status", "train", "test", "all"])
    ap.add_argument("--robot", help="обучить только этого робота")
    ap.add_argument("--seed", type=int, help="обучить только политику с этим seed")
    ap.add_argument("--device", help="вместо train.device: cpu, cuda")
    ap.add_argument("--name", help="приписка к папке результатов испытаний")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="изменить значение конфига")
    args = ap.parse_args()

    cfg = load_config(config_path, args.set)
    cfg.pop("_dir", None)
    robots, speeds = load_robots(cfg)
    if args.robot is not None and args.robot not in robots:
        raise SystemExit(f"нет робота {args.robot!r}, есть: {', '.join(robots)}")
    if args.seed is not None and args.seed not in cfg["train"]["seeds"]:
        raise SystemExit(f"seed {args.seed} нет в train.seeds = {cfg['train']['seeds']}")
    if args.action == "all" and (args.robot, args.seed) != (None, None):
        raise SystemExit("--robot и --seed только для train")

    signal.signal(signal.SIGTERM, signal.default_int_handler)      # docker stop – как Ctrl+C
    print("команды скорости: " + ", ".join(f"{k} = {v:.3f} м/с" for k, v in speeds.items()))
    if args.action == "status":
        status(robots, cfg)
    if args.action in ("train", "all"):
        train(robots, cfg, args.robot, args.seed, args.device)
    if args.action in ("test", "all"):
        test(robots, speeds, cfg, args.name)


if __name__ == "__main__":
    main()
