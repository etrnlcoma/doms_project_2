"""Обучение PPO для задачи flex: одна политика для гибких и жёстких голеней (PROJECT_SPEC.md, раздел 7).

Всё как у tasks.rigid.train, только среда FlexWalkerEnv и конфиг flex/config.toml.
Параметры голени EI, r, beta, f, L и v_cmd случайны в каждом эпизоде, политика их видит.
В доле params.rigid_fraction эпизодов голень жёсткая. Доля 1 – только жёсткий робот, 0 – только гибкий.

    uv run python -m tasks.flex.train --device cuda --name universal
    uv run python -m tasks.flex.train --name rigid_only --set "params.rigid_fraction=1.0"
    uv run python -m tasks.flex.train --name one_shank --set "params.rigid_fraction=0.0" \\
        --set "params.EI=[133, 133]" --set "params.r=[1, 1]" --set "params.beta=[0.001, 0.001]" \\
        --set "params.f=[0.05, 0.05]" --set "params.L=[0.5, 0.5]"

Запуски пишутся в logs/flex/<дата_время>[_<name>]/.
"""
from tasks.flex.env import CONFIG_PATH, FlexWalkerEnv
from tasks.rigid.train import main

if __name__ == "__main__":
    main(FlexWalkerEnv, CONFIG_PATH, __doc__)
