"""Run cs336_basics.train_transformer on a Modal A100.

One-time setup:
    uv run modal volume create cs336-data
    uv run modal volume put cs336-data cs336_basics/encoded_token_ids/TinyStories_train.npy /data/TinyStories_train.npy
    uv run modal secret create wandb WANDB_API_KEY=<your key>

Run (paths inside the container start with /vol, the mounted volume):
    uv run modal run --detach modal_train.py --args "--input_file /vol/data/TinyStories_train.npy \
        --valid_file /vol/data/TinyStories_valid.npy --dataset_name TinyStories --max_steps 5000 ..."

Checkpoints go to /vol/checkpoints unless --checkpoint_dir is given. Download them with
    uv run modal volume get cs336-data /checkpoints/<run_dir> ./
"""

import shlex
import subprocess

import modal

VOLUME_NAME = "cs336-data"
VOLUME_PATH = "/vol"
DEFAULT_CHECKPOINT_DIR = f"{VOLUME_PATH}/checkpoints"
GPU = "A100"  # 40 GB; Modal may upgrade it to 80 GB. "A100-80GB" requires 80 GB.
TIMEOUT_S = 24 * 60 * 60  # Modal's maximum for one call; the default is 5 minutes

app = modal.App("cs336-train")
volume = modal.Volume.from_name(VOLUME_NAME)
image = (
    modal.Image.debian_slim(python_version="3.12").uv_pip_install(
        "torch~=2.6.0", "numpy", "einops", "regex", "tqdm", "wandb"
    )
    # Only .py files are uploaded: not the data, checkpoints or secrets in cs336_basics/
    .add_local_python_source("cs336_basics")
)


def build_command(args: str) -> list[str]:
    """The training command for a string of train_transformer arguments.

    Adds --checkpoint_dir on the volume unless one is given, since the container's own
    disk is deleted when the run ends.
    """
    argv = shlex.split(args)
    if not any(a == "--checkpoint_dir" or a.startswith("--checkpoint_dir=") for a in argv):
        argv += ["--checkpoint_dir", DEFAULT_CHECKPOINT_DIR]
    return ["python", "-m", "cs336_basics.train_transformer", *argv]


@app.function(
    image=image,
    gpu=GPU,
    volumes={VOLUME_PATH: volume},
    secrets=[modal.Secret.from_name("wandb")],
    timeout=TIMEOUT_S,
)
def train(args: str) -> None:
    """Train on the GPU, saving checkpoints to the volume."""
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=False)
    try:
        subprocess.run(build_command(args), check=True)
    finally:
        volume.commit()  # Persist checkpoints, also those of a failed run


@app.local_entrypoint()
def main(args: str) -> None:
    """Start training with the given train_transformer arguments."""
    print("Command:", shlex.join(build_command(args)))
    train.remote(args)
