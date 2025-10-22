from dataclasses import dataclass
from enum import Enum
import json
import os
from typing import Any, Sequence

import requests

from mdp.distribution import ApproximatedDistribution
from mdp.utils import all_known
from simulation.action_transformer import ActionTransformer
from simulation.engine import Action, Block, Engine, ProposeBlock
from tree.tree import generate_tree, union_tree
from tree.utils import BaseNode, Slot


@dataclass
class Epoch:
    epoch_string: str
    votes: Sequence[int]


class Status(Enum):
    STARTED = "STARTED"
    ERROR = "ERROR"
    READY = "READY"


class BackEnd:
    def __init__(self, run_folder: str, config: dict[str, Any]):
        run_path = os.path.join(run_folder, "result.json")
        with open(run_path, "r") as f:
            self.run: dict[str, Any] = json.load(f)

        self.size_postfix: int = self.run["size_postfix"]
        self.number_of_validators: int = self.run["number_of_validators"]
        self.number_of_adv_validators: int = self.run["number_of_adv_validators"]

        self.actions: dict[int, dict[str, Any]] = {}  # slot ->
        self.knowledge: dict[int, dict[str, Epoch]] = {}

        # self.slot: int | None = None
        self.url: str = config["url"]
        self.source_url: str = config["source_url"]
        api = config["api"]
        self.view_key: str = api["view"]
        self.write_key: str = api["write"]

        self.epoch_strings: dict[int, Epoch] = {}
        self.engine: Engine | None = None
        self.action_transformer: ActionTransformer | None = None
        self.printer: str = ""
        self.actions: dict[Slot, list[dict[str, Any]]] = {}
        self.status = Status.STARTED

    def request_epoch(self, e: int) -> None:
        if e in self.epoch_strings:
            return

        url = f"{self.source_url}/epoch/{e}"
        response = requests.get(url, timeout=0.5)

        response.raise_for_status()
        data: dict = response.json()
        success: int = data["success"]
        if success:
            epoch_string = data["epoch_string"]
            assert type(epoch_string) is str
            assert len(epoch_string) == 32
            attestation = data["attestations"]
            assert type(attestation) is list
            assert len(attestation) == 32
            assert all(type(a) is int for a in attestation)
            epoch = Epoch(
                epoch_string=epoch_string,
                votes=attestation,
            )
            self.epoch_strings[e] = epoch

    def request_knowledge(self, e: int, canon_strings: list[str]) -> None:
        if e not in self.knowledge:
            self.knowledge[e] = {}

        assert all(len(canon) == 32 for canon in canon_strings)

        payload = {
            "epoch": e,
            "input": canon_strings,
        }
        url = f"{self.source_url}/randao"
        response = requests.post(url, timeout=0.5, json=payload)

        response.raise_for_status()
        resp_json: dict = response.json()

        assert e == resp_json["epoch"]
        epochs: list[dict[str, Any]] = resp_json["epochs"]
        assert type(epochs) is list
        assert all(type(entry) is dict for entry in epochs)
        for entry in epochs:
            assert type(entry["success"]) is int
            if entry["success"]:
                outcome = entry["outcome"]
                assert type(outcome) is str
                assert len(outcome) == 32
                assert set(outcome).issubset("CN")
                es = entry["epoch_string"]
                assert type(es) is str
                assert len(es) == 32
                assert set(es).issubset("AH")
                attestations = entry["attestations"]
                assert type(attestations) is list
                assert len(attestations) == 32
                assert all(type(v) is int for v in attestations)
                self.knowledge[e][outcome] = Epoch(es, attestations)

    def start(self):
        assert self.status == Status.STARTED
        self.status = (
            Status.ERROR
        )  # If interrupted with exception, the state of the BackEnd is unreliable
        url = f"{self.source_url}/time"
        response = requests.get(url, timeout=0.5)

        response.raise_for_status()
        resp_json: dict = response.json()

        slot = resp_json["slot"]
        assert type(slot) is int
        self.slot = Slot(slot, 0)
        self.head_slot = slot - 1

        self.epoch = slot // 32
        self.slot_0 = self.epoch * 32
        self.request_epoch(self.epoch)
        assert self.epoch in self.epoch_strings
        self.request_epoch(self.epoch + 1)

        relative_slot = slot % 32
        self.trees: dict[int, BaseNode[ApproximatedDistribution] | None] | None = None
        # self.tree_slot = None
        if 32 - self.size_postfix <= relative_slot:
            assert self.epoch + 1 in self.epoch_strings
            attack_string = (
                self.epoch_strings[self.epoch].epoch_string[relative_slot:]
                + "."
                + self.epoch_strings[self.epoch + 1].epoch_string[0]
            )
            self.before = attack_string.split(".")[0]
            alphas = self.epoch_strings[self.epoch].votes[relative_slot:]
            self.trees = generate_tree(attack_string, alphas=alphas)
            union_tree(self.trees)
            viable_slots = [
                slot for slot, tree in self.trees.items() if tree is not None
            ]

            if viable_slots:
                self.min_slot = min(viable_slots)
                # self.tree_slot = min(viable_slots) + slot_0
                self.tree = self.trees[self.min_slot]
                self.printer = "C" * self.min_slot
                self.action_transformer = ActionTransformer(
                    base_slot=self.min_slot - 1,
                    slot=self.min_slot,
                    alphas=self.epoch_strings[self.epoch].votes[self.min_slot:],
                    attack_string=self.epoch_strings[self.epoch].epoch_string[self.min_slot:]
                    + "."
                    + self.epoch_strings[self.epoch + 1].epoch_string[0],
                )

        self.status = Status.READY  # Onboarding ran without error, server is ready
        return {
            "status": "ok",
        }

    def progress(self) -> list[Action]:  # self.slot -> A
        relative_slot = self.slot.num % 32
        e = self.slot.num // 32

        new_actions: dict[Slot, list[dict[str, Any]]] = {}

        if relative_slot == 32 - self.size_postfix and self.slot.phase == 0:
            # self.trees = None
            self.epoch = self.slot.num // 32
            self.slot_0 = self.epoch * 32
            self.tree = None
            # self.tree_slot = None
            self.request_epoch(e + 1)
            assert e + 1 in self.epoch_strings
            attack_string = (
                self.epoch_strings[e].epoch_string[relative_slot:]
                + "."
                + self.epoch_strings[e + 1].epoch_string[0]
            )
            self.before = attack_string.split(".")[0]
            alphas = self.epoch_strings[e].votes[relative_slot:]
            self.trees = generate_tree(attack_string, alphas=alphas)
            union_tree(self.trees)
            viable_slots = [
                slot for slot, tree in self.trees.items() if tree is not None
            ]
            if viable_slots:
                # self.tree_slot = min(viable_slots) + slot_0
                self.min_slot = min(viable_slots)
                self.tree = self.trees[self.min_slot]
                slot = Slot(self.slot - self.slot_0, self.slot.phase)
                # start_slot = slot
                self.action_transformer = ActionTransformer(
                    base_slot=self.min_slot - 1,
                    slot=self.min_slot,
                    alphas=self.epoch_strings[self.epoch].votes[self.min_slot:],
                    attack_string=self.epoch_strings[self.epoch].epoch_string[self.min_slot:]
                    + "."
                    + self.epoch_strings[self.epoch + 1].epoch_string[0],
                )

                while slot < self.tree.slot:
                    if slot.phase == 0:
                        new_actions[slot] = [
                            {
                                "type": "propose",
                                "slot": slot.num,
                                "parent": slot.num - 1,
                            }
                        ]
                        self.head_slot = slot.num
                    else:
                        new_actions[slot] = [
                            {
                                "type": "vote",
                                "from_slot": slot.num,
                                "to_slot": slot.num - 1,
                            }
                        ]

                    slot += 1

        if self.tree is None or self.tree.reduced:
            if self.slot.phase == 0:
                new_actions[self.slot] = [
                    {
                        "type": "propose",
                        "slot": self.slot.num,
                        "parent": self.head_slot,
                    }
                ]
                self.head_slot = self.slot.num
            else:
                new_actions[self.slot] = [
                    {
                        "type": "vote",
                        "from_slot": self.slot.num,
                        "to_slot": self.head_slot,
                    }
                ]
        else: # if self.slot not in self.actions:
            while not self.tree.reduced and self.slot >= self.tree.slot:
                needs_knowledge = all_known(
                    self.before, self.printer, self.tree.slot.num + self.tree.slot.phase, self.min_slot
                )
                self.request_knowledge(self.epoch, list(needs_knowledge))
                assert all(k in self.knowledge[self.epoch] for k in needs_knowledge), f"{self.epoch=}\n{self.epoch_strings[self.epoch]=}\n{self.epoch_strings[self.epoch+1]=}\n{self.knowledge[self.epoch]=}\n{needs_knowledge=}"
                

        for sl, acts in new_actions.items():
            self.actions[sl] = self.actions.get(sl, []) + acts
            
        return self.actions[self.slot]
