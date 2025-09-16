from abc import ABC, abstractmethod
from dataclasses import dataclass


class Task(ABC):
    @abstractmethod
    def folder(self) -> str: ...

    def classification(self) -> bool:
        return False


class BaseTask(Task):
    def folder(self) -> str:
        return "base"


@dataclass
class DiffTask(Task):
    num_of_categories: int

    def folder(self) -> str:
        return f"diff_{self.num_of_categories}"

    def classification(self) -> bool:
        return True


@dataclass(frozen=True)
class ValueTask(Task):
    diff: int
    after: str

    def folder(self) -> str:
        return f"values_{self.diff}_after={self.after}"
