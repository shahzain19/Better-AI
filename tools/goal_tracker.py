"""
tools/goal_tracker.py — Simple goal / step tracker.
Moved from the orphaned goal.py at root.
"""

from dataclasses import dataclass, field


@dataclass
class Step:
    task: str
    done: bool = False


@dataclass
class Goal:
    description: str
    completed: bool = False
    steps: list[Step] = field(default_factory=list)

    def add_step(self, task: str) -> None:
        self.steps.append(Step(task=task))

    def finish_step(self, index: int) -> None:
        if 0 <= index < len(self.steps):
            self.steps[index].done = True
            if all(s.done for s in self.steps):
                self.completed = True

    def progress(self) -> str:
        done = sum(1 for s in self.steps if s.done)
        return f"{done}/{len(self.steps)} steps complete"
