from dataclasses import dataclass
from enum import Enum
import json
import logging
import os
import pickle
from typing import Any, Sequence

import numpy as np
import requests
import torch

from ai.base import BaseTask, DiffTask
from ai.eval import best_model, best_model_with_name, load_model
from mdp.distribution import ApproximatedDistribution, max_dists
from mdp.evaluate import evaluate
from mdp.utils import all_known
from simulation.action_transformer import ActionTransformer
from simulation.engine import Action, Block, Engine, ProposeBlock
from tree.tree import generate_tree, union_tree
from tree.utils import ActionSlot, BaseNode, EvalEntry, Slot
from utils import DATASET_FOLDER, get_commit_and_parents, read_depracated


@dataclass
class Epoch:
    epoch_string: str
    votes: Sequence[float]


class Status(Enum):
    STARTED = "STARTED"
    ERROR = "ERROR"
    READY = "READY"


class BackEnd:
    def __init__(self, run_path: str, config: dict[str, Any]):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        with open(run_path, "r") as f:
            self.run: dict[str, Any] = json.load(f)

        self.size_postfix: int = self.run["size_postfix"]
        self.number_of_validators: int = self.run["number_of_validators"]
        self.committee_size: int = self.number_of_validators // 32
        self.number_of_adv_validators: int = self.run["number_of_adv_validators"]
        self.diff_clusters: int = self.run["diff_cluster_size"]

        # self._actions: dict[int, dict[str, Any]] = {}  # slot ->
        self.knowledge: dict[int, dict[str, Epoch]] = {}

        # self.slot: int | None = None
        self.url: str = config["url"]
        self.source_url: str = config["source_url"]
        api = config["api"]
        self.view_key: str = api["view"]
        self.write_key: str = api["write"]

        self.dist_len: int = self.run["dist_compression_size"]
        self.dataset: str = self.run["dataset_name"]

        deprecated_commits = get_commit_and_parents(
            read_depracated(),
        )

        diff_model_entry = best_model_with_name(
            model_name=self.run["diff_model_name"],
            number_of_adv_validators=self.number_of_adv_validators,
            number_of_validators=self.number_of_validators,
            variant=DiffTask(self.diff_clusters),
            dataset_name=self.dataset,
            depracated_commits=deprecated_commits,
        )
        self.diff_model = load_model(
            path=diff_model_entry.path,
            input_size=self.size_postfix,
            device=self.device,
            variant=DiffTask(self.diff_clusters),
        ).eval()
        
        base_entry = best_model_with_name(
            model_name=self.run["base_model_name"],
            number_of_adv_validators=self.number_of_adv_validators,
            number_of_validators=self.number_of_validators,
            variant=BaseTask(),
            dataset_name=self.dataset,
            depracated_commits=deprecated_commits,
        )
        self.model_base = load_model(
            path=base_entry.path,
            input_size=self.size_postfix,
            device=self.device,
            variant=BaseTask(),
        ).eval()
        
        dataset_path = dist_path = os.path.join(
            DATASET_FOLDER,
            f"adv={self.number_of_adv_validators},all={self.number_of_validators}",
            self.dataset,
        )

        dist_path = os.path.join(
            dataset_path,
            "dist.pkl",
        )
        with open(dist_path, "rb") as f:
            self.all_dist: dict[int, ApproximatedDistribution] = pickle.load(f)
        diff_values_path = os.path.join(dataset_path, "diff_values.pkl")
        with open(diff_values_path, "rb") as f:
            self.diff_values: list[float] = pickle.load(f)

        self.epoch_strings: dict[int, Epoch] = {}
        self.engine: Engine | None = None
        self.action_transformer: ActionTransformer | None = None
        self.printer: str = ""
        self._actions: dict[Slot, list[dict[str, Any]]] = {}
        self.evaled_knowledge: dict[str, ApproximatedDistribution] = {}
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
                votes=[v / self.committee_size for v in attestation],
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
        response = requests.post(url, timeout=4.5, json=payload)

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
                self.knowledge[e][outcome] = Epoch(es, [v / self.committee_size for v in attestations])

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
        self.start_slot = slot
        self.head_slot = slot - 1

        self.epoch = slot // 32
        self.slot_0 = self.epoch * 32
        self.request_epoch(self.epoch)
        assert self.epoch in self.epoch_strings
        self.request_epoch(self.epoch + 1)

        relative_slot = slot % 32
        self.trees: dict[int, BaseNode[ApproximatedDistribution] | None] | None = None
        self.tree = None
        # self.tree_slot = None
        self.historic_action_transformer = None
        self.historic_actions: list[ActionSlot] = []
        self.produced_actions: dict[Slot, Action] = {}
        if 32 - self.size_postfix <= relative_slot:
            assert self.epoch + 1 in self.epoch_strings
            self.attack_string = (
                self.epoch_strings[self.epoch].epoch_string[relative_slot:]
                + "."
                + self.epoch_strings[self.epoch + 1].epoch_string[0]
            )
            self.before = self.attack_string.split(".")[0]
            alphas = self.epoch_strings[self.epoch].votes[relative_slot:]
            self.trees = generate_tree(self.attack_string, alphas=alphas)
            union_tree(self.trees)
            viable_slots = [
                slot for slot, tree in self.trees.items() if tree is not None
            ]
            
            
            if viable_slots:
                self.min_slot = min(viable_slots)
                with open("min_slots.txt", "a") as f: # TODO: DELETE
                    f.write(f"[{self.slot.num//32}] {self.min_slot=}\n")
                # self.tree_slot = min(viable_slots) + slot_0
                self.tree = self.trees[self.min_slot]
                self.printer = "C" * (self.min_slot - (32 - len(self.before)))
                self.action_transformer = ActionTransformer(
                    base_slot=self.min_slot - 1,
                    slot=self.min_slot,
                    alphas=self.epoch_strings[self.epoch].votes[self.min_slot:],
                    attack_string=self.epoch_strings[self.epoch].epoch_string[self.min_slot:]
                    + "."
                    + self.epoch_strings[self.epoch + 1].epoch_string[0],
                )
                # TODO: REMOVE:
                self.historic_action_transformer = ActionTransformer(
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
    
    def stop(self) -> None:
        self.status = Status.STARTED
        self.epoch_strings = {}
        self.knowledge = {}
        self.trees = None
        self.tree = None
    
    def __eval_data(data: EvalEntry[ApproximatedDistribution]) -> float:
        if not data.distributions:
            return data.const_min
        distr = max_dists(list(data.distributions.values()))
        return distr.max_const(data.const_min).expected_value()

    def progress(self) -> list[dict[str, Any]]:  # self.slot -> A
        assert self.status == Status.READY
        self.status = Status.ERROR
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
            self.attack_string = (
                self.epoch_strings[e].epoch_string[relative_slot:]
                + "."
                + self.epoch_strings[e + 1].epoch_string[0]
            )
            self.before = self.attack_string.split(".")[0]
            alphas = self.epoch_strings[e].votes[relative_slot:]
            self.trees = generate_tree(self.attack_string, alphas=alphas)
            union_tree(self.trees)
            viable_slots = [
                slot for slot, tree in self.trees.items() if tree is not None
            ]
            
            self.evaled_knowledge = {}
            if self.slot.num // 32 > self.start_slot // 32: # TODO: DELETE: DEBUGGING
                with open("printers.txt", "a", encoding="utf-8") as f:
                    f.write(f"[{self.slot.num // 32 - 1}] {self.printer}\n")
            
            if self.historic_action_transformer is not None:
                self.historic_action_transformer.append(self.historic_actions)
                
                reproduced_actions: dict[Slot, ActionSlot] = {}
                while self.historic_action_transformer.slot < Slot(32, 1):
                    sl = self.historic_action_transformer.slot
                    propose_actions, vote_actions = self.historic_action_transformer.progress()
                    reproduced_actions[sl] = (propose_actions, vote_actions)
                assert reproduced_actions == self.produced_actions, f"{reproduced_actions=}\n{self.produced_actions=}"
            
            self.historic_action_transformer = None
            self.historic_actions = []
            self.produced_actions = {}
            if viable_slots:
                # self.tree_slot = min(viable_slots) + slot_0
                self.min_slot = min(viable_slots)
                with open("min_slots.txt", "a") as f:
                    f.write(f"[{self.slot.num//32}] {self.min_slot=}\n")
                self.tree = self.trees[self.min_slot]
                
                # start_slot = slot
                self.action_transformer = ActionTransformer(
                    base_slot=self.min_slot - 1,
                    slot=self.min_slot,
                    alphas=self.epoch_strings[self.epoch].votes[self.min_slot:],
                    attack_string=self.epoch_strings[self.epoch].epoch_string[self.min_slot:]
                    + "."
                    + self.epoch_strings[self.epoch + 1].epoch_string[0],
                )
                # TODO: REMOVE:
                self.historic_action_transformer = ActionTransformer(
                    base_slot=self.min_slot - 1,
                    slot=self.min_slot,
                    alphas=self.epoch_strings[self.epoch].votes[self.min_slot:],
                    attack_string=self.epoch_strings[self.epoch].epoch_string[self.min_slot:]
                    + "."
                    + self.epoch_strings[self.epoch + 1].epoch_string[0],
                )
                
                self.printer = "C" * (self.min_slot - (32 - len(self.before)))
                
                slot = self.slot
                tree_slot = Slot(self.tree.slot.num + self.slot_0, self.tree.slot.phase)
                while slot < tree_slot:
                    if slot.phase == 0:
                        if self.epoch_strings[self.epoch].epoch_string[slot.num % 32] == "A":
                            new_actions[slot] = [
                                {
                                    "action": "propose",
                                    "slot": slot.num,
                                    "parent": slot.num - 1,
                                    "comment": 0,
                                }
                            ]
                        self.head_slot = slot.num
                    else:
                        new_actions[slot] = [
                            {
                                "action": "vote",
                                "from_slot": slot.num,
                                "to_slot": slot.num,
                                "amount": round(self.committee_size * self.epoch_strings[slot.num // 32].votes[slot.num % 32]),
                                "comment": 1,
                            }
                        ]

                    slot = slot.progress()
            else:
                self.printer = ""
        new_actions[self.slot] = new_actions.get(self.slot, [])
        if self.tree is None or (self.tree.reduced and self.action_transformer.slot >= Slot(32, 1)):
            if self.slot.phase == 0:
                epoch = self.slot.num // 32
                if self.epoch_strings[epoch].epoch_string[self.slot.num % 32] == "A":
                    new_actions[self.slot].append(
                        {
                            "action": "propose",
                            "slot": self.slot.num,
                            "parent": self.head_slot,
                            "comment": 2,
                        }
                    )
                self.head_slot = self.slot.num # TODO: WATCH OUT FOR SETTING IT ELSEWHERE
            else:
                new_actions[self.slot].append(
                    {
                        "action": "vote",
                        "from_slot": self.slot.num,
                        "to_slot": self.head_slot,
                        "amount": round(self.committee_size * self.epoch_strings[self.slot.num // 32].votes[self.slot.num % 32]),
                        "comment": 3,
                    }
                )
        else: # if self.slot not in self._actions:
            
            bin_e_plus_one = torch.tensor(
                [1 if ch == "A" else 0 for ch in self.epoch_strings[self.epoch + 1].epoch_string][-self.size_postfix:]
            ).to(self.device)
            tensor_votes_e_plus_one = torch.tensor(self.epoch_strings[self.epoch + 1].votes[-self.size_postfix:]).to(
                self.device
            )
            
            slot = Slot(self.slot.num - self.slot_0, self.slot.phase)
            
            while not self.tree.reduced and slot >= self.tree.slot:
                needs_knowledge = all_known(
                    self.before, self.printer, self.tree.slot.num + self.tree.slot.phase, 32 - len(self.before)
                )
                needs_knowledge = {("C" * (32 - len(self.before))) + k for k in needs_knowledge}
                assert all(len(k) == 32 for k in needs_knowledge) # TODO: DELETE
                needs_knowledge -= set(self.knowledge.get(self.epoch, {}))
                self.request_knowledge(self.epoch, list(needs_knowledge))
                assert all(k in self.knowledge[self.epoch] for k in needs_knowledge), f"{self.epoch=}\n{self.slot=}\n{self.epoch_strings[self.epoch]=}\n{self.epoch_strings[self.epoch+1]=}\n{len(self.knowledge[self.epoch])=}\n{len(needs_knowledge)=}"
                
            
                bin_arr = []
                votes_arr = []
                for new_knowledge in needs_knowledge:
                    bin_arr.append(
                        [1 if ch == "A" else 0 for ch in self.knowledge[self.epoch][new_knowledge].epoch_string][
                            -self.size_postfix:
                        ]
                    )
                    votes_arr.append(self.knowledge[self.epoch][new_knowledge].votes[-self.size_postfix:])

                bin_arr = torch.tensor(bin_arr).to(self.device)
                votes_arr = torch.tensor(votes_arr).to(self.device)
                diff = torch.argmax(
                    self.diff_model(bin_e_plus_one, tensor_votes_e_plus_one)
                ).item()
                if len(bin_arr):
                    predicted = self.model_base(bin_arr, votes_arr)

                    for pred, new_knowledge in zip(predicted, needs_knowledge):
                        val = self.knowledge[self.epoch][new_knowledge].epoch_string.count("A")

                        self.evaled_knowledge[new_knowledge] = ApproximatedDistribution(
                            np.array(
                                [
                                    val
                                    + float(pred)
                                    + (
                                        self.diff_values[diff]
                                        if self.knowledge[self.epoch][new_knowledge].epoch_string[0] == "A"
                                        else 0
                                    )
                                ]
                                * self.dist_len,
                                dtype=np.float64,
                            )
                        )
                        #logging.debug(f"{new_knowledge} => {self.knowledge[self.epoch][new_knowledge].epoch_string}")
                        #logging.debug(f"{self.evaled_knowledge[new_knowledge]=}")
                        #logging.debug(f"{len(self.evaled_knowledge)=}")
                        #logging.debug(f"{list(self.all_dist[0].distribution)=}")
                
                def dists(state: str):
                    pref = "C" * (32 - len(self.before)) + state[:len(self.before)]
                    return (
                        self.evaled_knowledge[pref]
                        if pref in self.knowledge[self.epoch]
                        else self.all_dist[diff]
                    )
                
                evaluate(
                    attack_string=self.attack_string,
                    trees=self.trees,
                    base_dist=dists,
                    node=self.tree,
                    printers=frozenset({self.printer}),
                    sacrifice_func=None,
                )

                best_link = max(self.tree.links, key=lambda link: BackEnd.__eval_data(link.data[self.printer]))
                actions = best_link.actions
                self.historic_actions.extend(actions)
                with open("act_transformer.txt", "a") as f:
                    for act in actions:
                        f.write(f"{act}\n")
                self.action_transformer.append(actions)
                self.printer = (self.printer + best_link.printer)[:len(self.before)]
                self.tree = best_link.node
            
            if self.tree.reduced:
                assert not self.tree.links
            
            if slot.num >= self.min_slot:
                propose, votes = self.action_transformer.progress()
                self.produced_actions[slot] = (propose, votes)
                for prop in propose:
                    new_actions[self.slot].append(
                        {
                            "action": "propose",
                            "slot": self.slot_0 + prop.block.slot,
                            "parent": self.slot_0 + prop.block.parent_slot,
                            "comment": 4,
                        }
                    )
                    # self.head_slot = self.slot_0 + prop.block.slot
                
                for vote in votes:
                    #self.epoch_strings[self.slot // 32].votes[self.slot % 32]
                    new_actions[self.slot].append(
                        {
                            "action": "vote",
                            "from_slot": self.slot_0 + vote.from_slot,
                            "to_slot": self.slot_0 + vote.to_slot,
                            "amount": int(self.committee_size * vote.amount),
                            "comment": 5,
                        }
                    )
                
                self.head_slot = self.slot_0 + self.action_transformer.head
            

        for sl, acts in new_actions.items():
            self._actions[sl] = self._actions.get(sl, []) + acts
        
        if self.epoch_strings[self.slot.num // 32].epoch_string[self.slot.num % 32] == "A" and self.slot.num % 32 == 0 and self.slot.phase == 0 and self.tree is not None and not self._actions.get(self.slot):
            self._actions[self.slot] = [
                {
                    "action": "propose",
                    "slot": self.slot.num,
                    "parent": self.head_slot,
                    "comment": 6,
                }
            ]
            self.head_slot = self.slot.num
        
        self.status = Status.READY
        result = self._actions[self.slot]
        
        with open("actions.txt", "a") as f:
            for a in result:
                f.write(f"[{self.slot.num},{self.slot.phase}] {a}\n")
        self.slot = self.slot.progress()
        
        return result
    
    def actions(self, slot: Slot) -> list[dict[str, Any]] | None:
        return self._actions.get(slot)
