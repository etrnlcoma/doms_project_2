"""Оптимизация гибкой голени обученной политикой (PROJECT_SPEC.md, раздел 7, шаги 1–3).

    uv run python -m tasks.optimize.run                       # всё по порядку
    uv run python -m tasks.optimize.run --name first --set nsga2.generations=10
    uv run python -m tasks.optimize.run --resume first        # продолжить прерванный расчёт
    uv run python -m tasks.optimize.run --check               # только проверка политики на случайных голенях
    docker compose run --rm dev uv run python -m tasks.optimize.run

Этапы:
  1. проверка политики: 100 случайных сочетаний, успех не ниже min_success, иначе остановка (--force – искать всё равно)
  2. жёсткий робот: сетка L × v_cmd → L_0, v_0, CoT_0
  3. NSGA-II: 6 параметров, минимум CoT и максимум скорости при успехе ≥ min_success
  4. перепроверка множества Парето на новых начальных условиях и выбор варианта по J
  5. жёсткий робот с L и v_cmd выбранного варианта – что даёт сама гибкость

Результат в results/optimize/<дата_время>[_<name>]/: trials.csv (все испытания), baseline.csv,
population.csv, pareto.csv, selected.json, pareto.png. Ctrl+C не теряет посчитанное: см. --resume.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from tasks.optimize.trials import VARS, TrialRunner, make_job
from tasks.rigid.env import PROJECT_ROOT, load_config
from tasks.rigid.play import find_run, policy_files

CONFIG_PATH = Path(__file__).resolve().parent / "config.toml"
FLEX_LOGS = PROJECT_ROOT / "logs" / "flex"


def decode(x: np.ndarray, search: dict) -> dict:
    """Точка поиска из [-1, 1]⁶ в параметры, для log_scale – по логарифму."""
    out = {}
    for u, k in zip(x, VARS):
        lo, hi = search[k]
        t = (float(u) + 1.0) / 2.0
        value = lo * (hi / lo) ** t if k in search["log_scale"] else lo + t * (hi - lo)
        out[k] = min(max(value, lo), hi)
    return out


def pareto_mask(cot: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Точки, для которых нет другой не хуже по обоим критериям и лучше хотя бы по одному."""
    return np.array([not np.any((cot <= c) & (v >= s) & ((cot < c) | (v > s))) for c, s in zip(cot, v)], dtype=bool)


def show(row: dict) -> str:
    shank = f"L={row['L']:.3f}" if row["kind"] == "rigid" else \
        f"EI={row['EI']:.0f} r={row['r']:.2f} beta={row['beta']:.5f} f={row['f']:+.3f} L={row['L']:.3f}"
    return (f"{shank} v_cmd={row['v_cmd']:.2f} | v={row['v']:.3f} м/с, CoT={row['CoT']:.4f}, "
            f"успех {row['success']:.0%} из {row['trials']}")


# ---------------------------------------------------------------------- этапы

def check_policy(runner: TrialRunner, cfg: dict) -> float:
    rng = np.random.default_rng(1)                     # не 0: с ним совпало бы первое поколение NSGA-II
    jobs = [make_job("flex", decode(rng.uniform(-1, 1, len(VARS)), cfg["search"]), i)
            for i in range(cfg["check"]["samples"])]
    share = float(np.mean([r["success"] for r in runner.run(jobs, "проверка политики")]))
    print(f"  успех {share:.0%}, нужно не меньше {cfg['trial']['min_success']:.0%}", flush=True)
    return share


def recheck_seeds(cfg: dict) -> range:
    first = cfg["recheck"]["first_seed"]
    return range(first, first + cfg["recheck"]["seeds"])


def baseline(runner: TrialRunner, cfg: dict, out: Path) -> tuple[dict, pd.DataFrame]:
    """Жёсткий робот. Опорная точка – наименьший CoT без падений, подтверждённый на новых seed."""
    b, need = cfg["baseline"], cfg["trial"]["min_success"]
    grid = [("rigid", {"L": L, "v_cmd": v}) for L in b["L"] for v in b["v_cmd"]]
    table = pd.DataFrame(runner.evaluate(grid, range(b["seeds"]), "жёсткий робот, сетка"))
    table.to_csv(out / "baseline.csv", index=False)
    for _, row in table[table.success == 1.0].sort_values("CoT").iterrows():
        ref = runner.evaluate([("rigid", {"L": row.L, "v_cmd": row.v_cmd})], recheck_seeds(cfg),
                              "жёсткий робот, перепроверка")[0]
        if ref["success"] >= need:
            print(f"  опорная точка: {show(ref)}", flush=True)
            return ref, table
    raise SystemExit("жёсткий робот падает во всех точках сетки – сравнивать не с чем")


def search(runner: TrialRunner, cfg: dict, out: Path) -> pd.DataFrame:
    """NSGA-II. Возвращает допустимые недоминируемые варианты последнего поколения."""
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import Problem
    from pymoo.optimize import minimize

    s, need, history = cfg["nsga2"], cfg["trial"]["min_success"], []

    class Shank(Problem):
        def __init__(self):
            super().__init__(n_var=len(VARS), n_obj=2, n_ieq_constr=1, xl=-1.0, xu=1.0)

        def _evaluate(self, X, out_, *args, **kwargs):
            gen = len(history) + 1
            rows = runner.evaluate([("flex", decode(x, cfg["search"])) for x in X], range(s["seeds"]),
                                   f"поколение {gen}/{s['generations']}")
            history.append(pd.DataFrame(rows).assign(generation=gen))
            pd.concat(history).to_csv(out / "population.csv", index=False)
            # Без успешных испытаний CoT и v не определены – штраф
            out_["F"] = np.array([[r["CoT"], -r["v"]] if r["success"] > 0 else [s["penalty_cot"], 0.0]
                                  for r in rows])
            out_["G"] = np.array([[need - r["success"]] for r in rows])
            ok = [r for r in rows if r["success"] >= need]
            if ok:
                print(f"  допустимых {len(ok)}/{len(rows)}, наименьший CoT {min(r['CoT'] for r in ok):.4f}, "
                      f"наибольшая v {max(r['v'] for r in ok):.3f}", flush=True)

    res = minimize(Shank(), NSGA2(pop_size=s["population"]), ("n_gen", s["generations"]), seed=s["seed"])
    if res.X is None:
        raise SystemExit("NSGA-II не нашёл ни одного варианта с нужной долей успешных испытаний")
    return pd.DataFrame([decode(x, cfg["search"]) for x in np.atleast_2d(res.X)])


def recheck(runner: TrialRunner, cfg: dict, front: pd.DataFrame, out: Path) -> pd.DataFrame:
    rows = runner.evaluate([("flex", p) for p in front.to_dict("records")], recheck_seeds(cfg),
                           "перепроверка множества Парето")
    table = pd.DataFrame(rows)
    ok = (table.success >= cfg["trial"]["min_success"]).to_numpy()
    table["pareto"] = False
    table.loc[ok, "pareto"] = pareto_mask(table.CoT[ok].to_numpy(), table.v[ok].to_numpy())
    table = table.sort_values("v").reset_index(drop=True)
    table.to_csv(out / "pareto.csv", index=False)
    print(f"  прошли {ok.sum()} из {len(table)}, на множестве Парето {table.pareto.sum()}", flush=True)
    return table


def select(table: pd.DataFrame, ref: dict, cfg: dict) -> dict | None:
    w = cfg["select"]
    ok = table[(table.success >= cfg["trial"]["min_success"]) & (table.v >= ref["v"])]
    if ok.empty:
        return None
    J = w["weight_cot"] * ok.CoT / ref["CoT"] + w["weight_v"] * ref["v"] / ok.v
    return {**ok.loc[J.idxmin()].drop("pareto").to_dict(), "J": float(J.min())}


def plot(table: pd.DataFrame, base: pd.DataFrame, ref: dict, best: dict | None, need: float, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, surface = "#191919", "#666666", "#ffffff"
    b = base[base.success >= need]
    rigid = b[pareto_mask(b.CoT.to_numpy(), b.v.to_numpy())].sort_values("v")
    flex = table[table.pareto].sort_values("v")
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150, facecolor=surface)
    ax.set_facecolor(surface)
    for d, color, marker, label in ((flex, "#257de0", "o", "гибкая голень, NSGA-II"),
                                    (rigid, "#f47230", "s", "жёсткая голень, сетка L × v_cmd")):
        ax.plot(d.v, d.CoT, color=color, lw=2, marker=marker, ms=8, mec=surface, mew=1.5, label=label)
    # Кружки – значения перепроверки, поэтому опорная точка может немного не совпасть с точкой сетки
    for p, text in [(ref, "опорная жёсткая")] + ([(best, "выбранная гибкая")] if best else []):
        ax.plot(p["v"], p["CoT"], "o", ms=14, mfc="none", mec=ink, mew=1.5)
        ax.annotate(text, (p["v"], p["CoT"]), xytext=(0, -22), textcoords="offset points",
                    ha="center", color=ink, fontsize=9)
    ax.set_xlabel("измеренная скорость, м/с", color=muted)
    ax.set_ylabel("CoT, меньше – лучше", color=muted)
    ax.set_title("Затраты энергии и скорость", color=ink, loc="left")
    ax.grid(color="#e7e7e7", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=muted, length=0)
    ax.margins(0.1)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.legend(frameon=False, labelcolor=ink)
    fig.tight_layout()
    fig.savefig(path, facecolor=surface)
    plt.close(fig)


# ---------------------------------------------------------------------- запуск

def git_commit() -> str:
    """Коммит кода; «+» – были незакоммиченные правки в src."""
    def git(*a):
        return subprocess.run(["git", *a], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout
    try:
        return git("rev-parse", "--short", "HEAD").strip() + ("+" if git("status", "--porcelain", "src") else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"                               # в контейнере git нет


def prepare(args) -> tuple[dict, Path]:
    """Конфиг и папка расчёта: новая или прежняя (--resume, тогда и конфиг прежний)."""
    if args.resume:
        if args.set or args.name:
            raise SystemExit("--resume продолжает расчёт с его прежним конфигом, --set и --name с ним не указывать")
        out = find_run(args.resume, PROJECT_ROOT / load_config(CONFIG_PATH)["output"]["results_dir"])
        return json.loads((out / "config.json").read_text()), out
    cfg = load_config(CONFIG_PATH, args.set)
    cfg.pop("_dir", None)
    run_dir = find_run(cfg["policy"]["run"], FLEX_LOGS)
    # Полное имя папки: приписка потом может указать на более новый запуск
    cfg["policy"]["run"] = run_dir.name if run_dir.parent == FLEX_LOGS else str(run_dir)
    policy_files(run_dir, cfg["policy"]["step"] or None)        # остановиться сразу, если файлов нет
    trained = json.loads((run_dir / "config.json").read_text())["params"]
    for k in VARS:
        lo, hi = cfg["search"][k]
        if not trained[k][0] <= lo <= hi <= trained[k][1]:
            raise SystemExit(f"search.{k} = [{lo}, {hi}] вне диапазона обучения политики {trained[k]}")
    cfg["commit"] = git_commit()
    name = "_".join([time.strftime("%Y-%m-%d_%H-%M-%S"), *([args.name] if args.name else [])])
    out = PROJECT_ROOT / cfg["output"]["results_dir"] / name
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2))
    return cfg, out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", help="приписка к папке результатов")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="изменить значение конфига")
    ap.add_argument("--resume", metavar="RUN", help="продолжить расчёт: имя папки или приписка")
    ap.add_argument("--check", action="store_true", help="только проверка политики")
    ap.add_argument("--force", action="store_true", help="искать, даже если политика не прошла проверку")
    args = ap.parse_args()

    cfg, out = prepare(args)
    pol, need = cfg["policy"], cfg["trial"]["min_success"]
    run_dir = find_run(pol["run"], FLEX_LOGS)
    print(f"политика: {run_dir.name}\nрезультаты: {out}", flush=True)
    runner = TrialRunner(run_dir, pol["step"] or None, cfg["trial"], cfg["output"]["workers"], out / "trials.csv",
                         {"policy": run_dir.name, "commit": cfg["commit"]})
    try:
        if check_policy(runner, cfg) < need and not args.force:
            raise SystemExit("политика падает слишком часто: сузить [search] или обучать дальше "
                             "(--force – искать всё равно)")
        if args.check:
            return
        ref, base = baseline(runner, cfg, out)
        table = recheck(runner, cfg, search(runner, cfg, out), out)
        best = select(table, ref, cfg)
        plot(table, base, ref, best, need, out / "pareto.png")
        result = {"baseline": ref, "selected": best}
        if best is None:
            print("нет варианта со скоростью не ниже опорной")
        else:
            same = runner.evaluate([("rigid", {"L": best["L"], "v_cmd": best["v_cmd"]})], recheck_seeds(cfg),
                                   "жёсткий робот с L и v_cmd выбранного")[0]
            result["rigid_same_L_v_cmd"] = same
            print(f"\nопорный жёсткий:          {show(ref)}\nвыбранный гибкий:         {show(best)}, J={best['J']:.3f}"
                  f"\nжёсткий, те же L и v_cmd: {show(same)}")
            print(f"\nпосмотреть:\n  uv run python -m tasks.flex.play --run {run_dir.name} "
                  + " ".join(f"--{k.replace('_', '-')}={best[k]:.5g}" for k in VARS))
        # NaN в JSON недопустим: у жёсткого робота EI, r, beta, f пустые
        clean = {name: d and {k: None if isinstance(v, float) and math.isnan(v) else v for k, v in d.items()}
                 for name, d in result.items()}
        (out / "selected.json").write_text(json.dumps(clean, ensure_ascii=False, indent=2))
        print(f"\nготово: {out}")
    except KeyboardInterrupt:
        raise SystemExit(f"\nпрервано, посчитанное сохранено. Продолжить: --resume {out.name}")
    finally:
        runner.close()


if __name__ == "__main__":
    main()
