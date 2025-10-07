from dataclasses import dataclass
from enum import Enum
import json
import os
from typing import Any, Sequence

import requests

from mdp.distribution import ApproximatedDistribution
from simulation.action_transformer import ActionTransformer
from simulation.engine import Action, Engine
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
        
        self.actions: dict[int, dict[str, Any]] = {} # slot -> 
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
    
    def start(self):
        assert self.status == Status.STARTED
        self.status = Status.ERROR # If interrupted with exception, the state of the BackEnd is unreliable
        url = f"{self.source_url}/time"
        response = requests.get(url, timeout=0.5)
        
        response.raise_for_status()
        resp_json: dict = response.json()
        
        slot = resp_json["slot"]
        assert type(slot) is int
        self.slot = Slot(slot, 0)
        
        
        e = slot // 32
        slot_0 = e * 32
        self.request_epoch(e)
        assert e in self.epoch_strings
        self.request_epoch(e + 1)
        
        relative_slot = slot % 32
        self.trees: dict[int, BaseNode[ApproximatedDistribution] | None] | None = None
        #self.tree_slot = None
        if 32 - self.size_postfix <= relative_slot:
            assert e + 1 in self.epoch_strings
            attack_string = self.epoch_strings[e].epoch_string[relative_slot:] + "." + self.epoch_strings[e + 1].epoch_string[0]
            alphas = self.epoch_strings[e].votes[relative_slot:]
            self.trees = generate_tree(
                attack_string, alphas=alphas
            )
            union_tree(self.trees)
            viable_slots = [slot for slot, tree in self.trees.items() if tree is not None]
            if viable_slots:
                #self.tree_slot = min(viable_slots) + slot_0
                self.tree = self.trees[min(viable_slots)]
        
        self.status = Status.READY # Onboarding ran without error, server is ready
        return {
            "status": "ok",
        }
    
    def progress(self) -> dict[Slot, list[Action]]: # self.slot -> A 
        relative_slot = self.slot.num % 32
        e = self.slot.num // 32
        slot_0 = e * 32
        
        result: dict[Slot, list[Action]] = {}
        
        if relative_slot == 32 - self.size_postfix and self.slot.phase == 0:
            #self.trees = None
            self.tree = None
            #self.tree_slot = None
            self.request_epoch(e + 1)
            assert e + 1 in self.epoch_strings
            attack_string = self.epoch_strings[e].epoch_string[relative_slot:] + "." + self.epoch_strings[e + 1].epoch_string[0]
            alphas = self.epoch_strings[e].votes[relative_slot:]
            self.trees = generate_tree(
                attack_string, alphas=alphas
            )
            union_tree(self.trees)
            viable_slots = [slot for slot, tree in self.trees.items() if tree is not None]
            if viable_slots:
                #self.tree_slot = min(viable_slots) + slot_0
                min_slot = min(viable_slots)
                self.tree = self.trees[min_slot]
                slot = self.slot
                tree_slot = Slot(self.tree.slot.num + slot_0, self.tree.slot.phase)
                #while slot < self.tree.
        
        if self.tree is None or self.tree.reduced:
            pass
        
                
    
    
        
        