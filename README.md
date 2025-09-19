# RANDAO Daemon

<img src="./images/randao_daemon.png" alt="RANDAO Daemon" width="75%">

Warning: The project is intended for educational purposes only, we do not condome harmful usage on any live systems without explicit authorization.

RANDAO Daemon is a technology capable of executing one of the most profiting RANDAO manipulation attacks against Ethereum PoS settings. We used a realistic attestation model compared to previous [works](https://eprint.iacr.org/2025/037.pdf). One can verify our results by connecting the simulator to the a REST API. Feel free to implement your own simulator for independent verification.

## Setup

Create your configuration in a yaml similarly to [default.yaml](./default.yaml):
```yaml
number_of_validators: 1000000
number_of_adv_validators: 280000 # Size of your pool you control
size_postfix: 15 # Number of slots considered at the end of the epoch
epoch_sample_size: 4000 # Number of epoch strings generated randomly with size_postfix. These will be used to create utilities, then train the neural network on 
votes_sample: 5000 # Permutations on validators generated. Later, we draw uniformly from this set, because its expensive.
dist_compression_size: 8 # Precision of distributions
diff_cluster_size: 3 # Number of clusters (>=2)
tree_batching: 200 # We rotate this many large trees
iteration: 10 # Number of value iterations
dataset_name: randao
train_weight: 0.8 # Size of epoch_sample_size to be included in the training dataset
val_weight: 0.15 # Size of epoch_sample_size to be included in the val dataset
model_name: daemon
train_rounds: 3 # Number of trains started / task
batch_size: 32
lr: 0.0001 # learning rate
weight_up_zero_class_options: # hyperparameters of one task
  - 1.5
  - 2.0
  - 2.5
epochs: 400 # length of training
save_every: 5 # intervals of saving the models
infer_rounds: 50000 # number of rounds during simulation
```

Ensure you have installed [NVIDIA Toolchain](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
Build docker:
```bash
docker build -t randaodaemon:latest .
```

Precomputate your models:
```bash
sudo docker run --rm \
    --gpus all \
    -v $(pwd):/srv \
    randaodaemon:latest \
    python3 -m create_model default.yaml
```