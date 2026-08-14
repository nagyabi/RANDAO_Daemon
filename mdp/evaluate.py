from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable

from frozendict import frozendict
import numpy as np
from mdp.distribution import (
    ApproximatedDistribution,
    T_Distribution,
    binom_compressed,
    compress_distribution,
    max_dists,
)
from tree.tree import aggressive_cut, cut_printer, delete_single_choices, generate_tree, simplify_trees, union_tree
from tree.utils import BaseLink, BaseNode, EvalEntry, Slot
from utils import SLOTS_PER_EPOCH


def evaluate(
    attack_string: str,
    trees: dict[int, BaseNode[EvalEntry[T_Distribution]] | None],
    base_dist: Callable[[str], T_Distribution],
    node: BaseNode[EvalEntry[T_Distribution]],
    printers: frozenset[str],
    sacrifice_func: Callable[[str], int] | None = None,
):
    before, _ = attack_string.split(".")
    slot_0 = SLOTS_PER_EPOCH - len(before)
    l_bef = len(before)

    def sacrifice(printer: str) -> int:
        return sum([a == "A" and p == "N" for a, p in zip(before, printer)])

    if sacrifice_func is None:
        sacrifice_func = sacrifice

    def known(printer: str, slot: int) -> bool:
        assert len(printer) >= l_bef
        return all(
            [
                a == "A" or p == "N"
                for a, p in zip(before[slot - slot_0 :], printer[slot - slot_0 :])
            ]
        )

    def evaluate_rec(
        node: BaseNode[EvalEntry[T_Distribution]], printers: frozenset[str]
    ) -> BaseLink[EvalEntry[T_Distribution]] | None:
        new_prefixes = printers - set(node.data)
        if node.reduced:
            assert not node.links
            assert node.slot.num not in trees

            for prefix in new_prefixes:
                node.data[prefix] = EvalEntry(
                    {
                        prefix: base_dist(prefix).increase_sacrifice(
                            sacrifice_func(prefix)
                        )
                    },
                )
            return
        if not new_prefixes:
            return

        for link in node.links:
            new_printers: frozenset[str] = frozenset(
                {(prefix + link.printer)[:l_bef] for prefix in new_prefixes}
            )
            evaluate_rec(link.node, new_printers)

        curr_slot = node.slot.num + node.slot.phase

        for prefix in new_prefixes:
            eval_entry = EvalEntry[T_Distribution]()

            for link in node.links:
                new_prefix: str = (prefix + link.printer)[:l_bef]
                link.data[prefix] = EvalEntry(
                    distributions={},
                    const_min=link.node.data[new_prefix].const_min,
                )
                # link_slot = link.node.slot.num + link.node.slot.phase

                unknown_dists: list[T_Distribution] = [
                    dist
                    for printer, dist in link.node.data[
                        new_prefix
                    ].distributions.items()
                    if not known(printer, curr_slot)
                ]
                if unknown_dists:
                    unknown_dist = max_dists(unknown_dists)
                else:
                    unknown_dist = None

                any_known = False
                for printer, dist in link.node.data[new_prefix].distributions.items():
                    if known(printer, curr_slot):
                        any_known = True
                        if unknown_dist:
                            new_dist = dist.max_unknown(unknown_dist)
                        else:
                            new_dist = dist
                        link.data[prefix].distributions[printer] = new_dist
                        if printer in eval_entry.distributions:
                            eval_entry.distributions[printer] = (
                                eval_entry.distributions[printer].max_same(new_dist)
                            )
                        else:
                            eval_entry.distributions[printer] = new_dist

                if not any_known:
                    assert unknown_dist is not None
                    link.data[prefix].const_min = max(
                        link.data[prefix].const_min, unknown_dist.expected_value()
                    )
                eval_entry.const_min = max(
                    eval_entry.const_min, link.data[prefix].const_min
                )

            for printer in list(eval_entry.distributions):
                eval_entry.distributions[printer] = eval_entry.distributions[
                    printer
                ].max_const(eval_entry.const_min)

            node.data[prefix] = eval_entry

    evaluate_rec(node, printers)


def evaluate_fast(
    attack_string: str,
    trees: dict[int, BaseNode[EvalEntry[T_Distribution]] | None],
    base_dist: T_Distribution,
    node: BaseNode[EvalEntry[T_Distribution]],
    sacrifice_func: Callable[[int, str], int] | None = None,
):
    before, _ = attack_string.split(".")
    slot_0 = SLOTS_PER_EPOCH - len(before)
    l_bef = len(before)

    def sacrifice(printer_slot: int, printer: str) -> int:
        # assert len(before[printer_slot - slot_0:]) == len(printer), f"{before=} {printer=} {slot_0=}"
        return sum([a == "A" and p == "N" for a, p in zip(before[printer_slot - slot_0:], printer)])

    if sacrifice_func is None:
        sacrifice_func = sacrifice

    def known(printer: str, slot: int) -> bool:
        # assert len(printer) >= l_bef
        
        # assert len(printer[len(printer) - 1 - (SLOTS_PER_EPOCH - slot) :]) == len(before[slot - slot_0 :]), f"{printer=} {before=} {slot=} {slot_0=}"
        return all(
            [
                a == "A" or p == "N"
                for a, p in zip(before[::-1][:max(0, 32 - slot)], printer[::-1][:max(0, 32 - slot)])
            ]
        )

    def evaluate_rec(
        node: BaseNode[EvalEntry[T_Distribution]]
    ) -> BaseLink[EvalEntry[T_Distribution]] | None:
        if node.data:
            return
        
        if node.reduced:
            assert not node.links
            assert node.slot.num not in trees

            
            node.data[""] = EvalEntry(
                {
                    "": base_dist
                },
            )
            return
        

        for link in node.links:
            # new_printers: frozenset[str] = frozenset(
            #     {(prefix + link.printer)[:l_bef] for prefix in new_prefixes}
            # )
            evaluate_rec(link.node)

        curr_slot = node.slot.num + node.slot.phase

        
        eval_entry = EvalEntry[T_Distribution]()

        for link in node.links:
            sac = sacrifice_func(node.printer_slot, link.printer)
            assert node.printer_slot + len(link.printer) == link.node.printer_slot
            # new_prefix: str = (prefix + link.printer)[:l_bef]
            link.data[""] = EvalEntry(
                distributions={},
                const_min=link.node.data[""].const_min - sac,
            )
            # link_slot = link.node.slot.num + link.node.slot.phase

            unknown_dists: list[T_Distribution] = [
                dist
                for printer, dist in link.node.data[
                    ""
                ].distributions.items()
                if not known(link.printer + printer, curr_slot)
            ]
            if unknown_dists:
                unknown_dist = max_dists(unknown_dists).increase_sacrifice(sac)
            else:
                unknown_dist = None

            any_known = False
            for printer, dist in link.node.data[""].distributions.items():
                
                new_printer = link.printer + printer
                if known(new_printer, curr_slot):
                    any_known = True
                    new_dist = dist.increase_sacrifice(sac)
                    if unknown_dist:
                        new_dist = new_dist.max_unknown(unknown_dist)
                    
                    
                    link.data[""].distributions[new_printer] = new_dist
                    if new_printer in eval_entry.distributions:
                        eval_entry.distributions[new_printer] = (
                            eval_entry.distributions[new_printer].max_same(new_dist)
                        )
                    else:
                        eval_entry.distributions[new_printer] = new_dist

            if not any_known:
                assert unknown_dist is not None, f"{node.slot=} {node.printer_slot=} {link.printer=} {link.node.slot=} {link.node.printer_slot=}"
                link.data[""].const_min = max(
                    link.data[""].const_min, unknown_dist.expected_value()
                )
            eval_entry.const_min = max(
                eval_entry.const_min, link.data[""].const_min
            )

        for printer in list(eval_entry.distributions):
            eval_entry.distributions[printer] = eval_entry.distributions[
                printer
            ].max_const(eval_entry.const_min)

        node.data[""] = eval_entry
        assert all(len(d) == 32 - node.printer_slot for d in eval_entry.distributions)

    evaluate_rec(node)

class ComputationalTree(ABC):
    idx: int
    
    @abstractmethod
    def serialize(self) -> str:
        pass
    
@dataclass
class MaxNode(ComputationalTree):
    idx: int
    nodes: list[int]
    
    def serialize(self) -> str:
        assert self.nodes
        return f"max {len(self.nodes)} " + " ".join(f"[{node}]" for node in self.nodes)
        

@dataclass
class UnknownMaxNode(ComputationalTree):
    idx: int
    known: int
    unknown: int
    
    def serialize(self) -> str:
        return f"max_unknown [{self.known}] [{self.unknown}]"

@dataclass
class MaxSame(ComputationalTree):
    idx: int
    nodes: list[int]
    
    def serialize(self) -> str:
        return f"max_same {len(self.nodes)} " + " ".join(f"[{node}]" for node in self.nodes)

@dataclass
class MaxConst(ComputationalTree):
    idx: int
    nodes: list[int]
    
    def serialize(self) -> str:
        return f"max_const {len(self.nodes)} " + " ".join(f"[{node}]" for node in self.nodes)
    
@dataclass
class IncreaseSacrifice(ComputationalTree):
    idx: int
    node: int
    sacrifice: int

    def serialize(self) -> str:
        return f"increase [{self.node}] {-self.sacrifice}"

@dataclass
class BaseCompNode(ComputationalTree):
    idx: int
    
    def serialize(self):
        return "B"

@dataclass
class ExpectedValue(ComputationalTree):
    idx: int
    node: int
    
    def serialize(self):
        return f"E [{self.node}]"

@dataclass
class MaxDistConst(ComputationalTree):
    idx: int
    dist: int
    const: int
    
    def serialize(self):
        return f"max_dist_const [{self.dist}] [{self.const}]"

def produce_friendly_tree(
    attack_string: str,
    trees: dict[int, BaseNode[dict[str, ComputationalTree]] | None],
    node: BaseNode[dict[str, ComputationalTree]],
    printers: frozenset[str],
    sacrifice_func: Callable[[str], int] | None = None,
) -> dict[int, ComputationalTree]:
    before, _ = attack_string.split(".")
    slot_0 = SLOTS_PER_EPOCH - len(before)
    l_bef = len(before)

    def sacrifice(printer: str) -> int:
        return sum([a == "A" and p == "N" for a, p in zip(before, printer)])

    if sacrifice_func is None:
        sacrifice_func = sacrifice

    def known(printer: str, slot: int) -> bool:
        assert len(printer) >= l_bef
        return all(
            [
                a == "A" or p == "N"
                for a, p in zip(before[slot - slot_0 :], printer[slot - slot_0 :])
            ]
        )
    result: dict[int, ComputationalTree] = {0: BaseCompNode(0)}
    base_sac_to_id: dict[int, int] = {0: 0}
    # base_sac_id = 1
    
    idx = 1
    def produce_rec(
        node: BaseNode[dict[str, ComputationalTree]], printers: frozenset[str]
    ) -> None:
        nonlocal idx
        new_prefixes = printers - set(node.data)
        if node.reduced:
            assert not node.links
            assert node.slot.num not in trees

            for prefix in new_prefixes:
                node.data[prefix] = {}
                sacr = sacrifice_func(prefix)
                if sacr in base_sac_to_id:
                    node.data[prefix][prefix] = result[base_sac_to_id[sacr]]
                else:
                    result[idx] = IncreaseSacrifice(idx, 0, sacr)
                    node.data[prefix][prefix] = result[idx]
                    base_sac_to_id[sacr] = idx
                    
                    idx += 1
                #node.data[prefix] = EvalEntry(
                    #{
                        #prefix: base_dist(prefix).increase_sacrifice(
                            #sacrifice_func(prefix)
                        #)
                    #},
                #)
            return
        if not new_prefixes:
            return

        for link in node.links:
            new_printers: frozenset[str] = frozenset(
                {(prefix + link.printer)[:l_bef] for prefix in new_prefixes}
            )
            produce_rec(link.node, new_printers)

        curr_slot = node.slot.num + node.slot.phase

        for prefix in new_prefixes:
            eval_entry: dict[str, list[ComputationalTree]] = {}
            cmins: list[ComputationalTree] = []
            # eval_entry = EvalEntry[T_Distribution]()
            # rescent_return

            for link in node.links:
                new_prefix: str = (prefix + link.printer)[:l_bef]
                link.data[prefix] = {}
                if "cmin" in link.node.data[new_prefix]:
                    cmins.append(link.node.data[new_prefix]["cmin"])
                #link.data[prefix] = #EvalEntry(
                #    distributions={},
                #    const_min=link.node.data[new_prefix].const_min,
                #)
                # link_slot = link.node.slot.num + link.node.slot.phase

                unknown_dists: list[ComputationalTree] = [
                    dist
                    for printer, dist in link.node.data[
                        new_prefix
                    ].items()
                    if not known(printer, curr_slot)
                ]
        
                unknown_dist: ComputationalTree | None
                if not unknown_dists:
                    unknown_dist = None
                elif len(unknown_dists) > 1:
                    unknown_dist = MaxNode(idx=idx, nodes=[u.idx for u in unknown_dists])
                    result[idx] = unknown_dist
                    idx += 1
                    if idx % 10_000 == 0:
                        print(f"{idx=}")
                else:
                    unknown_dist = unknown_dists[0]

                any_known = False
                for printer, dist in link.node.data[new_prefix].items():
                    if known(printer, curr_slot):
                        any_known = True
                        new_dist: ComputationalTree
                        if unknown_dist:
                            new_dist = UnknownMaxNode(idx, dist.idx, unknown_dist.idx)
                            result[idx] = new_dist
                            idx += 1
                            if idx % 10_000 == 0:
                                print(f"{idx=}")
                        else:
                            new_dist = dist
                        link.data[prefix][printer] = new_dist
                        if printer in eval_entry:
                            # assert False, "Assumption is that this should not happen"
                            eval_entry[printer].append(new_dist)
                        else:
                            eval_entry[printer] = [new_dist]

                if not any_known:
                    assert unknown_dist is not None
                    exp_val = ExpectedValue(idx=idx, node=unknown_dist.idx)
                    result[idx] = exp_val
                    idx += 1
                    if idx % 10_000 == 0:
                        print(f"{idx=}")
                    cmins.append(exp_val)
                    #link.data[prefix].const_min = max(
                    #    link.data[prefix].const_min, unknown_dist.expected_value()
                    #)
                #eval_entry.const_min = max(
                #    eval_entry.const_min, link.data[prefix].const_min
                #)

            true_entry: dict[str, ComputationalTree] = {}
            for printer, entry in eval_entry.items():
                if len(entry) == 1:
                    true_entry[printer] = entry[0]
                else:
                    samed = MaxSame(idx=idx, nodes=[e.idx for e in entry])
                    result[idx] = samed
                    idx += 1
                    if idx % 10_000 == 0:
                        print(f"{idx=}")
                    true_entry[printer] = samed
            if cmins:
                if len(cmins) == 1:
                    cmin = cmins[0]
                else:
                    cmin = MaxConst(idx=idx, nodes=[c.idx for c in cmins])
                    result[idx] = cmin
                    idx += 1
                    if idx % 10_000 == 0:
                        print(f"{idx=}")
                
                for printer in list(true_entry):
                    true_entry[printer] = MaxDistConst(idx=idx, dist=true_entry[printer].idx, const=cmin.idx)
                    result[idx] = true_entry[printer]
                    idx += 1
                    if idx % 10_000 == 0:
                        print(f"{idx=}")

            node.data[prefix] = true_entry

    produce_rec(node, printers)
    return result

def count_vert(start: BaseNode) -> int:

    visited_ids: set[int] = set()

    def dfs(node):
        node_id = id(node)
        if node_id in visited_ids:
            return
        visited_ids.add(node_id)

        for edge in node.links:
            dfs(edge.node)

    dfs(start)
    return len(visited_ids)

def count_leaves(start: BaseNode) -> int:
    visited_leafs: set[int] = set()
    considered: set[int] = set()
    
    def addleafs(v: BaseNode):
        if id(v) in considered:
            return 
        
        if v.reduced:
            visited_leafs.add(id(v))
        
        for e in v.links:
            addleafs(e.node)
        
        considered.add(id(v))
        
    addleafs(start)
    
    return len(visited_leafs)

def dp(start: BaseNode) -> int:
    node_to_count: dict[int, int] = {}
    
    def count(v: BaseNode):
        if id(v) in node_to_count:
            return
        
        assert v.reduced == (not v.links)
        if v.reduced:
            node_to_count[id(v)] = 1
            return
        
        r = 0
        for e in v.links:
            count(e.node)
            r += node_to_count[id(e.node)]
        
        node_to_count[id(v)] = r
    
    count(start)
    return node_to_count[id(start)]
    
def count_slots(node: BaseNode) -> dict[Slot, int]:
    result: dict[Slot, int] = defaultdict(int)
    already_counted: set[int] = set()
    
    def count(v: BaseNode):
        if id(v) in already_counted:
            return
        already_counted.add(id(v))
        
        result[v.slot] += 1
        for l in v.links:
            count(l.node)

    count(node)

    return dict(result)    

def count_link_slot_stats(v: BaseNode) -> dict[tuple[int, int], int]:
    result: dict[tuple[int, int], int] = defaultdict(int)
    already_counted: set[int] = set()
    
    def count(v: BaseNode):
        if id(v) in already_counted:
            return
        already_counted.add(id(v))
        
        for l in v.links:
            count(l.node)
            result[(v.slot.num, l.node.slot.num)] += 1
    
    count(v)
    return result

def count_printer_slot_stats(v: BaseNode) -> dict[tuple[int, int], int]:
    result: dict[tuple[int, int], int] = defaultdict(int)
    already_counted: set[int] = set()
    
    def count(v: BaseNode):
        if id(v) in already_counted:
            return
        already_counted.add(id(v))
        
        for l in v.links:
            count(l.node)
            result[(v.printer_slot, l.node.printer_slot)] += 1
    
    count(v)
    return result

def count_no_new_edges(attack_string: str, v: BaseNode) -> None:
    before = attack_string.split(".")[0]
    slot_0 = 32 - len(before)
    result: int = 0
    already_counted: set[int] = set()
    
    def count(v: BaseNode):
        nonlocal result
        if id(v) in already_counted:
            return
        already_counted.add(id(v))
        
        
        for l in v.links:
            count(l.node)
            result += int("H" in before[v.slot.num + v.slot.phase - slot_0: l.node.slot.num + l.node.slot.phase - slot_0])
    
    count(v)
    return result

def label(v: BaseNode):
    pass

def visualize_graph(node: BaseNode):
    from pyvis.network import Network
    net = Network(
        height="900px",
        width="100%",
        directed=True,
        bgcolor="#111",
        font_color="white"
    )

    
    nodes: list[tuple[str, int]] = []
    #    ("A", 5),
    #    ("B", 4),
    #    ("C", 4),
    #    ("D", 3),
    #    ("E", 2),
    #]
    # base_level = node.slot.num

    edges: list[tuple[str, str, str]] = []
    #    ("A", "B", "1010"),
    #    ("A", "C", "11"),
    #    ("B", "D", ""),
    #    ("C", "D", "001"),
    #    ("D", "E", "0"),
    #]
    id_to_vert: dict[int, str] = {}
    
    def build_graph(v: BaseNode) -> str:
        if id(v) in id_to_vert:
            return id_to_vert[id(v)]

        label = str(len(nodes))
        nodes.append((label, 2 * v.printer_slot + v.slot.num * 2 + v.slot.phase))# v.slot.num * 2 + v.slot.phase))
        for l in v.links:
            assert v.slot.num <= l.node.slot.num
            assert v.slot < l.node.slot or l.printer
            o_id = build_graph(l.node)
            edges.append((label, o_id, l.printer))
        
        
        id_to_vert[id(v)] = label
        return label
    
    build_graph(node)
    print("GRAPH BUILDED")
    print(f"{len(nodes)=}")
    print(f"{len(edges)=}")
    


    for node, level in nodes:
        net.add_node(
            node,
            label=node,
            y=-level * 150,
            fixed={"y": True},
            physics=False
        )

    for i, (u, v, bits) in enumerate(edges):
        roundness = 0.2 + (i % 5) * 0.1
        
        net.add_edge(
            u,
            v,
            label=bits,                 # keep graph clean
            title=f"printer: {bits}", # hover tooltip
            arrows="to",
            smooth={
                "enabled": True,
                "type": "curvedCW" if i % 2 == 0 else "curvedCCW",
                "roundness": roundness
            }
        )
    

    net.toggle_physics(False)
    
    net.write_html("dag.html", open_browser=True)
    

if __name__ == "__main__":
    alpha = 0.20002

    dist = binom_compressed(alpha, 8)
    attack_string = "AHA.H"#"AHAAAHHHAAAHAAHAAAHHAAA.A"  # AHHHAHAH "AAHAAAHHAAA.A"#
    trees = generate_tree(
        attack_string, alphas=[alpha] * len(attack_string.split(".")[0]), splitting=False
    )

    union_tree(trees)
    print("TREE PRODUCED")
    min_slot = min([k for k, v in trees.items() if v is not None])
    tree = trees[min_slot]
    print(f"{count_vert(tree)=}")
    print(f"{count_leaves(tree)=}")
    print(f"{dp(tree):_}")
    
    print("CUTTING...")
    delete_single_choices(trees)
    tree = trees[min_slot]
    print(f"{count_vert(tree)=}")
    print(f"{count_leaves(tree)=}")
    print(f"{dp(tree):_}")
    print("EXTRA CUTTING...")
    simplify_trees(trees)
    tree = trees[min_slot]
    print(f"{count_vert(tree)=}")
    print(f"{count_leaves(tree)=}")
    print(f"{dp(tree):_}")
    print("AGAIN...")
    delete_single_choices(trees)
    cut_printer(trees)
    tree = trees[min_slot]
    print(f"{count_vert(tree)=}")
    print(f"{count_leaves(tree)=}")
    print(f"{dp(tree):_}")
    
    
    print("==========")
    print(f"{count_no_new_edges(attack_string, tree)=}")
    print("==========")
    covered: set[int] = set()
    def count_one_out(v: BaseNode):
        if id(v) in covered:
            return
        covered.add(id(v))
        assert len(v.links) != 1
        assert len(v.links) == len(set(l.printer for l in v.links))
        for l in v.links:
            count_one_out(l.node)
    
    """
    print("AGGRESSIVE CUTTING...")
    aggressive_cut(trees)
    tree = trees[min_slot]
    print(f"{count_vert(tree)=}")
    print(f"{count_leaves(tree)=}")
    print(f"{dp(tree):_}")
    """
    
    
    dist = count_slots(tree)
    data = sorted(dist.items(), key=lambda x: x[0])
    for sl, occ in data:
        print(f"{sl} => {occ}")
        
    link_stats = count_printer_slot_stats(tree)
    link_sorted = sorted(link_stats.items(), key=lambda x: x[0])
    for (fr_sl, to_sl), c in link_sorted:
        print(f"({fr_sl} -> {to_sl}) => {c}")
    
    
    visualize_graph(tree)
    exit(0)
    result = produce_friendly_tree(
        attack_string=attack_string,
        trees=trees,
        node=tree,
        printers=frozenset({""}),
    )
    
    for i, row in result.items():
        print(f"[{i}] {row.serialize()}")
    
    
    """
    evaluate(
        attack_string=attack_string,
        trees=trees,
        base_dist=lambda _: dist,
        node=trees[30],
        printers=frozenset({""}),
        sacrifice_func=None,
    )
    eval_entry = trees[30].data[""]
    distr = max_dists(list(eval_entry.distributions.values()))
    distr = distr.max_const(eval_entry.const_min)
    exp_val = distr.expected_value()
    print(exp_val)
    print(exp_val / SLOTS_PER_EPOCH * 100)
    """
