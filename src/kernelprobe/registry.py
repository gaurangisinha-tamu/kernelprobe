"""Name-to-task lookup, so a task can be named across a process boundary."""

from __future__ import annotations

from .library.tasks import ALL_TASKS
from .task import Task

_TASKS: dict[str, Task] = {t.name: t for t in ALL_TASKS}


def register(task: Task) -> Task:
    _TASKS[task.name] = task
    return task


def get_task(name: str) -> Task:
    try:
        return _TASKS[name]
    except KeyError:
        raise KeyError(f"unknown task {name!r}; known: {', '.join(sorted(_TASKS))}") from None


def task_names() -> list[str]:
    return sorted(_TASKS)
