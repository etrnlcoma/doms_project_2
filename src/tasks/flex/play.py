"""Показать обученную политику flex: в окне MuJoCo или в видео mp4.

Всё как у tasks.rigid.play, плюс параметры голени --EI, --r, --beta, --f (и --L).
Не заданные выбираются случайно из params запуска, один раз на весь показ.

    uv run python -m tasks.flex.play --run universal
    uv run python -m tasks.flex.play --run universal --EI 100 --r 1.5 --beta 0.001 --f 0.03 --L 0.5 --v-cmd 1.2
    uv run python -m tasks.flex.play --run universal --rigid --L 0.5 --v-cmd 1.2     # жёсткие голени
    uv run python -m tasks.flex.play --run universal --video results/flex/videos/universal.mp4 --episodes 3
"""
from tasks.flex.env import FlexWalkerEnv
from tasks.rigid.play import main

if __name__ == "__main__":
    main(FlexWalkerEnv, "flex", __doc__)
