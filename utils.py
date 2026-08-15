import json
import os
from git import Repo

CACHE_FOLDER = ".cache"
DATASET_FOLDER = ".dataset"
MODEL_FOLDER = ".models"
RUN_FOLDER = ".runs"
EPSILON = 2e-5
PROPOSER_BOOST = 0.4
SLOTS_PER_EPOCH = 32
NUMERICAL_EPSILON = 1e-8


def get_current_commit(repo_path="."):
    """
    Returns the current commit hash (HEAD) of the given repo.
    """
    repo = Repo(repo_path)
    return repo.head.commit.hexsha


def get_commit_and_parents(commit_hash: str, repo_path: str = "."):
    """
    Given a commit hash, return all commits that are this commit or older.
    Includes the input commit itself.
    """
    repo = Repo(repo_path)
    commit = repo.commit(commit_hash)

    # Traverse parents (ancestors) including itself
    commits = list(repo.iter_commits(rev=commit.hexsha))
    return [c.hexsha for c in commits]


def get_cache_folder(
    depracated_commit: str,
    base_folder: str,
    repo_path=".",
    write: bool = True,
    additional_commits: list[str] | None = None,
) -> str | None:
    """
    Finds or creates a cache folder based on versioning rules.
    """
    os.makedirs(base_folder, exist_ok=True)
    index_file = os.path.join(base_folder, "cache_index.json")

    # Load or init index
    if os.path.exists(index_file):
        with open(index_file, "r") as f:
            index: dict[str, list[str]] = json.load(f)
    else:
        index = {}

    current_commit = get_current_commit(repo_path)
    all_deprecated_commits = set(get_commit_and_parents(depracated_commit, repo_path))

    # Check each existing folder (sorted numerically)
    chosen_id: str = None
    for folder_id in sorted(index, key=int):
        commits = set(index[folder_id])
        if not all_deprecated_commits.intersection(commits):
            commits.add(current_commit)
            if additional_commits is not None:
                commits.update(additional_commits)
            chosen_id = folder_id
            index[folder_id] = list(commits)
            break
    if chosen_id is None:
        if not write:
            return None
        # No good folder, create a new one
        if index:
            next_id = max(map(int, index.keys())) + 1
        else:
            next_id = 0
        chosen_id = str(next_id)
        index[chosen_id] = [current_commit]

    # Persist updated index
    if write:
        with open(index_file, "w") as f:
            json.dump(index, f, indent=2)

    # Ensure the chosen cache folder exists
    chosen_path = os.path.join(base_folder, chosen_id)
    os.makedirs(chosen_path, exist_ok=True)

    return chosen_path


def read_depracated() -> str:
    with open("DEPRACATED_COMMIT", "r") as f:
        return f.read().strip()

def path_format(
    adv: str,
    all_vals: str,
    splitting: bool,
    realistic_votes: bool,
) -> str:
    plus = ("" if splitting else ",splitting=False") + ("" if realistic_votes else ",realistic_votes=False")
    return f"adv={adv},all={all_vals}{plus}"

if __name__ == "__main__":
    commit = get_current_commit()
    print(get_commit_and_parents(commit))
