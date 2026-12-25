# Окружение проекта. Зависимости – из pyproject.toml и uv.lock, ставит uv.
# Код в образ не копируется: каталог проекта монтируется в /workspace (см. docker-compose.yml).
# Поменяли зависимости в pyproject.toml → uv lock → docker compose build.

FROM python:3.12-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /uvx /usr/local/bin/

# Пользователь с UID/GID хоста, чтобы файлы в logs/ и results/ не принадлежали root
ARG UID=1000
ARG GID=1000
# Сборка torch: cpu (образ flex-walker:latest) или gpu (CUDA 13.2, образ flex-walker:gpu)
ARG TORCH=cpu

# Окружение uv лежит вне /workspace, чтобы его не перекрыл смонтированный каталог
# и не путался с .venv хоста. UV_NO_SYNC: в контейнере `uv run` не трогает окружение,
# пакет tasks берётся через PYTHONPATH.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_NO_SYNC=1 \
    PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/workspace/src

# OpenGL для MuJoCo:
#   окно viewer      – GLFW + X11 (libglfw3, libx*)
#   без экрана       – EGL (libegl*) или OSMesa (libosmesa6)
#   запись видео     – ffmpeg
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglx-mesa0 libgl1-mesa-dri \
        libegl1 libegl-mesa0 libosmesa6 \
        libglfw3 libx11-6 libxext6 libxrandr2 libxinerama1 libxcursor1 libxi6 libxxf86vm1 \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-install-project --no-cache --no-default-groups --group dev --group ${TORCH}

RUN groupadd --gid ${GID} dev \
    && useradd --uid ${UID} --gid ${GID} --create-home --shell /bin/bash dev

USER dev

CMD ["bash"]
