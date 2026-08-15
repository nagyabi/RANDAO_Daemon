# RANDAO Daemon

<img src="./images/randao_daemon.png" alt="RANDAO Daemon" width="75%">

Warning: The project is intended for educational purposes only, we do not condone harmful usage on any live systems without explicit authorization.

RANDAO Daemon is a research system, which improves the effectiveness of RANDAO manipulations on Ethereum PoS. Compared to previous [works](https://eprint.iacr.org/2025/037.pdf), we used a realistic attestation model. One can verify our results through our REST API (Not maintained). Feel free to implement your own simulator for independent verification or use [ours](https://github.com/nagyabi/ethereum_simulation).

## Results

We compare our results with the papers [Forking the RANDAO](https://eprint.iacr.org/2025/037.pdf) and [Slot à la carte](https://eprint.iacr.org/2025/219.pdf). We considered the KPI `effective stake`, which is the probability (`%`) the adversary can propose and finalize a `block` / `slot`. One of the goals of the consensus protocol is to ensure fairness: everyone proposes blocks in proportion to their stake share. It means that if an adversary has an `effective stake` larger than their `stake share`, they violated fairness and proposed more blocks than their fair share.

WARNING: The previous 2 works assumed that the adversary has the same amount of voting power in every slot, while RANDAO Daemon uses a more accurate distribution of `adversarial proposers`/`committee`.

| Stake of the adversary | Forking the RANDAO | Slot à la carte | RANDAO Daemon | Selfish Mining |
| :---------------------:|:------------------:|:---------------:|:-------------:|:--------------:|
| 5%                     | 5.05%              | 5.07%           | 5.05%         | 5.24%          |
| 10%                    | 10.19%             | 10.23%          | 10.20%        | 10.92%         |
| 15%                    | 15.42%             | 15.51%          | 15.42%        | 17.01%         |
| 20%                    | 20.95%             | 21.00%          | 20.85%        | 23.51%         |
| 25%                    | 26.60%             | 26.80%          | 26.87%        | 30.48%         |
| 30%                    | 32.83%             | 33.43%          | 34.15%        | 38.06%         |
| 35%                    | 40.28%             | 44.36%          | 49.74%        | 46.55%         |
| 40%                    | 47.49%             | 53.08%          | 58.45%        | 56.74%         |
| 45%                    | 53.77%             | 60.00%          | 63.03%        | 70.94%         |

<img src="./images/comparison.png" alt="RANDAO Daemon" width="75%">

## Setup

Create your configuration in a yaml similarly to [default.yaml](./default.yaml):
```yaml
number_of_validators: 1000000 # ensure that it is divisible by 32
number_of_adv_validators: 280000 # Size of your pool you control
splitting: true # whether splitting attack is enabled
realistic_votes: true # voting powers are constant in each slot if set to false, otherwise they vary just like on Ethereum
size_postfix: 20 # Number of slots considered at the end of the epoch
epoch_sample_size: 4000 # Number of epoch strings generated randomly with size_postfix. These will be used to create utilities, then train the neural network on 
votes_sample: 5000 # Permutations on validators generated. Later, we draw uniformly from this set, because its expensive.
dist_compression_size: 128 # Precision of distributions
diff_cluster_size: 3 # Number of clusters (>=2)
tree_batching: 100 # We rotate this many large trees
iteration: 2 # Number of value iterations
dataset_name: randao
train_weight: 0.8 # Size of epoch_sample_size to be included in the training dataset
val_weight: 0.15 # Size of epoch_sample_size to be included in the val dataset
model_name: daemon
train_rounds: 3 # Number of trains started per task
batch_size: 32
lr: 0.0001 # learning rate
weight_up_zero_class_options: # hyperparameters of one task
  - 1.5
  - 2.0
  - 2.5
epochs: 400 # length of training
save_every: 5 # intervals of saving the models
infer_rounds: 10 # number of rounds (epochs) during simulation
slot_capture: false # must be set to false, currently not supported for server setup
warmup_rounds: 10 # number of epochs before the slot we wish to `capture`
understand_in_minutes: true # if true, then the inference runs for 'infer_rounds' many minutes, currently it is set to 10 
```

Ensure you have installed [NVIDIA Toolchain](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)

### Build
Virtual environments are satisfactory as a setup if you only wish to measure the performance of the RANDAO manipulation.

Optionally if you wish to deploy the server, build the docker image:
```bash
docker build -t randaodaemon:latest .
```

Alternatively, you can work in a python virtual environment (**recommended**):
```bash
python -m ven venv
source venv/bin/activate
pip install -r requirements.txt
```
Finally, build the C++ accelerated module:
```bash
python setup.py build_ext --inplace
```


### Precomputate your models

Precomputation produces a run yaml file under `.runs` folder. The key `inference_result` holds the number of proposed blocks on average during the simulation. Additionally it produces every model necessary to run the server.

WARNING: The repo folder is mounted even for server setup. For the offline precomputation the model can be saved in the `.models` folder.

Docker based:
```bash
docker run --rm \
    --gpus all \
    -v $(pwd):/srv \
    randaodaemon:latest \
    bash -c "git config --global --add safe.directory /srv && python3 -m create_model default.yaml"
```
Virtual environment based:
```bash
python3 -m create_model default.yaml
```

### To summarize your results, simply run:
```bash
python3 report.py
```
The generated report appears in `results.csv`.

### Running server (Not Maintained)

This phase is only necessary if you wish to verify independently the performance of the produced model and do not trust the simulation. 

If you wish not to mount the repo, you must rebuild the docker with the extra row `COPY . .` and start it without the `-v $(pwd):/srv` flag.

In [config.yaml](./config.yaml) provide the path of the run yaml file produced in the previous step.

```bash
docker run --rm --gpus all -v $(pwd):/srv -p 8001:8001 --network host randaodaemon:latest bash -c "git config --global --add safe.directory /srv && uvicorn main:app --host 0.0.0.0 --port 8001"
```

## API Specification

The server in itself is not standalone. While we implemented the [blockchain simulation](https://github.com/nagyabi/ethereum_simulation) server, you are welcome to independently verify our results and implement a different simulator. RANDAO Daemon requires an endpoint serving data about the (simulated) blockchain. After which it can return which action to execute (e.g. where to vote or how to build a block).

### `GET /start`
The server will request information necessary for the ``attack``. The server is ready.

Response:
```json
{
  "status": "ok"
}
```

### `GET /stop`
Stops the ``attack``.
Response:
```json
{
  "status": "ok"
}
```

### `GET /advance`
Advances the slot to the next slot number and to the next phase.
`propose` -> `vote`
`vote` -> `propose` - slot := slot + 1

Response:
```json
{
  "status": "ok"
}
```

### `POST /actions`
Queries actions for the given slot

Request:
```json
{
  "slot": 12,
  "phase": "vote",
  "subscribe_url": "url"
}
```
where `subscribe_url` is optional. If provided and the server is busy, the results will be posted there eventually.

Expected response:
```json
{
  "status": "ok",
  "slot": 12,
  "phase": "vote",
  "actions": [
    {
      "action": "vote",
      "to_slot": 11,
      "from_slot": 11,
      "amount": 178000
    },
    {
      "action": "propose",
      "slot": 10,
      "parent": 9
    }
  ]
}
```

Response in case the server is still computing for the slot:
```json
{
  "status": "pending",
  "message": "Data does not exists for this slot"
}
```

## Simulation server specification
The implementation of the simulation must follow the given specification

### `GET /time`
Responds with the current slot and epoch:
```json
{
  "status": "ok",
  "epoch": 1,
  "slot": 35
}
```

### `GET /epoch/{epoch}`
Returns who proposes which slot and the adequate number of attestators for each slot.


An epoch string is a 32 long string with "A" and "H" characters. "A" denotes the slots controlled by the adversary, while "H" everone else's slot (honest).
Response:
```json
{
  "status": "ok",
  "epoch": 12,
  "success": 1,
  "epoch_string": "AHHHAHHHAA...A",
  "attestations": [
    123,
    543,
    ...,
    831
  ]
}
```

### `POST randao/`
Returns the epoch string and votes corresponding to the input's 32 long canonical strings contains characters "N" and "C" corresponding to the slots of `epoch`. "N" denotes a noncanonical (i.e. missed or reorged) slot, while "C" a canonical (proposed).
Request:
```json
{
  "epoch": 12,
  "input": [
    "CCCNCCNC...N",
    "NCNNCCCC...C"
  ]
}
```

In the response, success denotes whether the RANDAO and the validators are precomputable at the moment:
```json
{
  "status": "ok",
  "epoch": 12,
  "epochs": [
    {
      "outcome": "CCCNCCNC...N",
      "success": 1,
      "epoch_string": "AHHHAHHHAA...A",
      "attestations": [
        123,
        543,
        ...,
        831
      ]
    },
    {
      "outcome": "NCNNCCCC...C",
      "success": 0,
    }
  ]
}
```