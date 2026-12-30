"""This script will take the tokenized data and train a transformer model on it."""

import argparse
import itertools
import os
import time

import numpy as np
import torch

import wandb
from cs336_basics.optimizer import (
    AdamW,
    compute_cross_entropy,
    learning_rate_schedule,
    make_param_groups,
)
from cs336_basics.training_loop import (
    ActivationNorms,
    compute_gradient_norms,
    compute_parameter_norms,
    data_loading,
    estimate_val_loss,
    gradient_clipping,
    load_training_state,
    make_checkpoint_dir,
    save_checkpoint,
)
from cs336_basics.transformer import TransformerLM

DEFAULT_CHECKPOINT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints")


def parse_args() -> argparse.Namespace:
    """Parse the command line arguments (model and optimizer hyperparameters, logging, checkpointing)."""
    parser = argparse.ArgumentParser(description="Train a Transformer Language Model.")
    # Training data file
    parser.add_argument("--input_file", type=str, help="Path to training data.")
    parser.add_argument("--valid_file", type=str, default="", help="Path to validation data.")
    # Model hyperparameters
    parser.add_argument("--vocab_size", type=int, default=10000, help="Vocabulary size of the model.")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for training.")
    parser.add_argument("--context_length", type=int, default=1024, help="Context length for the model.")
    parser.add_argument("--n_layers", type=int, default=48, help="Number of transformer layers.")
    parser.add_argument("--n_heads", type=int, default=25, help="Number of attention heads.")
    parser.add_argument("--d_model", type=int, default=1600, help="Dimension of the model.")
    parser.add_argument("--theta", type=float, default=1e4, help="Theta hyperparameter for RoPE.")
    # Optimizer hyperparameters
    # Stopping: give --max_steps, --max_time or both; training stops at whichever comes first.
    parser.add_argument("--max_steps", type=int, default=None, help="Maximum number of training steps.")
    parser.add_argument(
        "--max_time",
        type=float,
        default=None,
        help="Maximum training wall-clock time in minutes, counted across resumes from checkpoints.",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=1e-2,
        help="Weight decay for the optimizer.",
    )
    parser.add_argument("--beta1", type=float, default=0.9, help="Beta1 hyperparameter for AdamW.")
    parser.add_argument("--beta2", type=float, default=0.999, help="Beta2 hyperparameter for AdamW.")
    parser.add_argument("--eps", type=float, default=1e-8, help="Epsilon for AdamW.")
    parser.add_argument("--max_norm", type=float, default=1, help="Maximum L2-norm for gradient clipping.")
    parser.add_argument("--lr_max", type=float, default=3e-4, help="Maximum learning rate.")
    parser.add_argument("--lr_min", type=float, default=3e-5, help="Minimum learning rate.")
    parser.add_argument("--w_step", type=int, default=300, help="Warm-up steps.")
    parser.add_argument("--c_step", type=int, default=10000, help="Cosine annealing steps.")
    # Logging and checkpointing
    parser.add_argument("--val_fraction", type=float, default=0.1, help="Fraction of data for validation.")
    parser.add_argument(
        "--training_loss_interval",
        type=int,
        default=100,
        help="Interval for logging training loss.",
    )
    parser.add_argument(
        "--validation_loss_interval",
        type=int,
        default=100,
        help="Interval for logging validation loss.",
    )
    parser.add_argument(
        "--perplexity",
        action="store_true",
        help="Whether to log perplexity along with validation loss.",
    )
    parser.add_argument(
        "--checkpoint_interval",
        type=int,
        default=1000,
        help="Interval for saving model checkpoints.",
    )
    parser.add_argument(
        "--norm_interval",
        type=int,
        default=100,
        help="Interval for logging activation, gradient, and parameter norms.",
    )
    parser.add_argument(
        "--eval_iterations",
        type=int,
        default=10,
        help="Number of iterations to average validation loss over.",
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default=DEFAULT_CHECKPOINT_DIR,
        help="Directory to save checkpoints. Defaults to cs336_basics/checkpoints.",
    )
    parser.add_argument("--dataset_name", type=str, help="Name of the dataset.")
    parser.add_argument(
        "--model_name",
        type=str,
        default="transformer",
        help="Model name used in the checkpoint directory name.",
    )
    parser.add_argument(
        "--checkpoint_to_load",
        type=str,
        default="",
        help="Checkpoint to load.",
    )
    parser.add_argument(
        "--notes",
        type=str,
        default=None,
        help="Notes for the wandb run. On resume, replaces the run's notes only if given.",
    )
    # Debugging
    parser.add_argument(
        "--overfit_batch",
        action="store_true",
        help="Debug: train on one fixed batch at every step; a working model drives its loss near 0.",
    )
    args = parser.parse_args()
    if args.max_steps is None and args.max_time is None:
        parser.error("give --max_steps, --max_time, or both")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max_steps must be at least 1")
    if args.max_time is not None and not args.max_time > 0:  # Also rejects nan, which would never stop
        parser.error("--max_time must be positive")
    return args


def _synchronize(device: torch.device) -> None:
    """Wait for queued GPU work, so a wall-clock reading covers it."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def main() -> None:
    """Train a transformer language model on tokenized data."""
    args = parse_args()

    # Load dataset
    dataset = np.load(args.input_file, mmap_mode="r")

    # Set device
    training_device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )

    # Initialize model and optimizer; Move model to appropriate device.
    # d_ff is left to the model: ~8/3 * d_model, rounded up to a multiple of 64.
    transformer_model = TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        num_layers=args.n_layers,
        num_heads=args.n_heads,
        d_model=args.d_model,
        theta=args.theta,
        tie_weights=True,  # checkpoints so far are tied
    )
    transformer_model.to(training_device)
    # No weight decay on RMSNorm gains and the (tied) embedding
    optimizer = AdamW(
        make_param_groups(transformer_model, args.weight_decay),
        lr=args.lr_max,  # Initial lr, will be updated in the loop
        weight_decay=args.weight_decay,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
    )

    # Split training and validation datasets
    if args.valid_file:
        val_dataset = np.load(args.valid_file, mmap_mode="r")
        train_dataset = dataset
    else:
        split_idx = int(len(dataset) * (1 - args.val_fraction))
        train_dataset = dataset[:split_idx]
        val_dataset = dataset[split_idx:]

    start_step = 1
    run_id = ""

    # Load checkpoint if provided
    prior_elapsed = 0.0  # Training seconds spent before this process, from the checkpoint
    if args.checkpoint_to_load:
        start_step, run_id, prior_elapsed = load_training_state(args.checkpoint_to_load, transformer_model, optimizer)
        start_step = start_step + 1
        if args.max_steps is not None:
            assert start_step <= args.max_steps, "Checkpoint step exceeds max steps."
        if args.max_time is not None:
            assert prior_elapsed < args.max_time * 60, "Checkpoint training time exceeds max time."

    # Initialize Weights & Biases logging
    if run_id:
        run = wandb.init(
            project="cs336-basics-transformer-training",
            id=run_id,
            resume="must",
            notes=args.notes,
        )
    else:
        run = wandb.init(
            project="cs336-basics-transformer-training",
            config=vars(args),
            notes=args.notes,
        )
    if args.checkpoint_to_load:
        checkpoint_path = os.path.dirname(args.checkpoint_to_load)
    else:
        checkpoint_path = make_checkpoint_dir(run, args.model_name, args.dataset_name, args.checkpoint_dir)

    model_parameters = list(transformer_model.parameters())

    # Training wall-clock time: counted from here (setup excluded) and added to the
    # time of earlier runs saved in the checkpoint. Read without a GPU sync, so it can
    # trail the GPU by the few steps still queued.
    max_time_s = args.max_time * 60 if args.max_time is not None else None
    loop_start = time.perf_counter()

    def elapsed_time() -> float:
        return prior_elapsed + (time.perf_counter() - loop_start)

    # Debug mode: sample one batch and reuse it at every step
    fixed_batch = None
    if args.overfit_batch:
        fixed_batch = data_loading(train_dataset, args.batch_size, args.context_length, training_device)
        print("Debug: overfitting one fixed batch; validation loss still uses the validation set.")

    # Training loop
    steps = itertools.count(start_step) if args.max_steps is None else range(start_step, args.max_steps + 1)
    for t in steps:
        log_norms = (t == 1) or (t % args.norm_interval == 0)

        # Get batch data
        if fixed_batch is not None:
            inputs, targets = fixed_batch
        else:
            inputs, targets = data_loading(train_dataset, args.batch_size, args.context_length, training_device)

        # Forward pass and compute loss. Activation norms are measured only on
        # steps that log them.
        if log_norms:
            with ActivationNorms(transformer_model) as activation_norms:
                logits = transformer_model(inputs)
        else:
            logits = transformer_model(inputs)
        loss = compute_cross_entropy(logits, targets)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        if log_norms:  # Before clipping, as the gradient norm is logged pre-clip
            gradient_l2_norm, gradient_rms_norm = compute_gradient_norms(model_parameters)
        gradient_clipping(model_parameters, args.max_norm)

        # Adjust learning rate
        lr = learning_rate_schedule(t, args.lr_max, args.lr_min, args.w_step, args.c_step)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        # Log training loss
        if (t == 1) or (t % args.training_loss_interval == 0):
            loss_value = loss.item()
            elapsed_minutes = elapsed_time() / 60
            run.log({"training_loss": loss_value, "elapsed_minutes": elapsed_minutes}, step=t)
            print(f"Step {t}: Loss = {loss_value:.4f}, Elapsed = {elapsed_minutes:.2f} min")

        # Log validation loss
        if (t == 1) or (t % args.validation_loss_interval == 0):
            validation_loss, perplexity = estimate_val_loss(
                args.eval_iterations,
                val_dataset,
                args.batch_size,
                args.context_length,
                transformer_model,
                training_device,
                args.perplexity,
            )
            run.log(
                {
                    "validation_loss": validation_loss,
                    "perplexity": perplexity,
                },
                step=t,
            )
            print(f"Step {t}: Validation Loss = {validation_loss:.4f}")

        # Log norms
        if log_norms:
            activation_rms_norm, activation_per_module_rms_norms = activation_norms.rms_norms()
            parameter_l2_norm, parameter_rms_norm = compute_parameter_norms(model_parameters)
            logits_rms_norm = logits.detach().float().square().mean().sqrt().item()
            activation_per_module_rms_norms_payload = {
                f"activation_rms_norm/{module_name}": norm
                for module_name, norm in activation_per_module_rms_norms.items()
            }
            run.log(
                {
                    "gradient_l2_norm": gradient_l2_norm,
                    "gradient_rms_norm": gradient_rms_norm,
                    "parameter_l2_norm": parameter_l2_norm,
                    "parameter_rms_norm": parameter_rms_norm,
                    "activation_rms_norm": activation_rms_norm,
                    "logits_rms_norm": logits_rms_norm,
                    **activation_per_module_rms_norms_payload,
                },
                step=t,
            )

        # Update model parameters
        optimizer.step()

        # Stop at max_steps or once out of time; the final model is saved after the loop
        if t == args.max_steps or (max_time_s is not None and elapsed_time() >= max_time_s):
            break

        # Save intermediate checkpoints
        if t % args.checkpoint_interval == 0:
            save_checkpoint(
                transformer_model,
                optimizer,
                t,
                run.id,
                f"{checkpoint_path}/checkpoint_step_{t}.pt",
                elapsed_time=elapsed_time(),
            )

    # Always save the final model, at whichever limit stopped training
    _synchronize(training_device)
    total_elapsed = elapsed_time()
    save_checkpoint(
        transformer_model,
        optimizer,
        t,
        run.id,
        f"{checkpoint_path}/final_model.pt",
        elapsed_time=total_elapsed,
    )
    print("Final model saved.")
    run.summary["final_step"] = t
    run.summary["training_hours"] = total_elapsed / 3600
    print(f"Trained to step {t} in {total_elapsed / 60:.2f} min ({total_elapsed / 3600:.3f} h).")

    # Finish Weights & Biases run
    run.finish()


if __name__ == "__main__":
    main()
