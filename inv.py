from collections import defaultdict
import pickle

import numpy as np
from mdp.value_iteration import AttackStringVotes

path = ".cache/value_iteration/adv=200000,all=1000000,size=15,sample=4000,distsize=8,clusters=2,slot_capture=True/0/values.pkl"
path2 = ".cache/value_iteration/adv=220000,all=1000000,size=15,sample=4000,distsize=8,clusters=3/0/values.pkl"
path3 = ".cache/value_iteration/adv=100000,all=1000000,size=15,sample=4000,distsize=8,clusters=3/0/values.pkl"
val = pickle.load(open(path, "rb"))
values = val[5]
min_k = min(values[10].keys())
data = values[10][min_k]
row = sorted(set(data.values()))
dist = defaultdict(int)
sh = 0
for k, v in data.items():
    dist[v] += 1
    if sh < 10 and v > 0:
        sh += 1
        print(k)
        print(v)
        print()
        print()


for k, v in sorted(dist.items(), key=lambda x: x[0]):
    print(float(k), "=>", int(v))
print(list(data.items())[1])
exit(0)

print(row)
print(len(row))
