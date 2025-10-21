# src/train_qa.py

import os, re
import argparse
import csv
import time
from datetime import datetime
from typing import Dict

import numpy as np
import matplotlib.pyplot as plt
from datasets import Dataset
from transformers import (
    AutoModelForQuestionAnswering,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    TrainerCallback,
)

from utils import get_logger, seed_everything
from Span_Selection.src.dataset_utils import (
    get_tokenizer,
    build_hf_dataset_from_processed,
    prepare_train_features,
    prepare_validation_features,
    postprocess_qa_predictions_fast,
    compute_em,
)

logger = get_logger("train_qa")


# ---------- Helpers to write CSV safely ----------
class CSVLogger:
    def __init__(self, path: str, append: bool = False):
        self.path = path
        self.fieldnames = ["global_step", "epoch", "loss", "periodic_em", "wall_time_s"]
        os.makedirs(os.path.dirname(self.path), exist_ok=True)

        self.offset_s = 0.0  # to preserve wall-time continuity on resume
        file_exists = os.path.exists(self.path)

        if append and file_exists:
            # read last non-empty row to get previous wall_time_s
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    last = None
                    for row in csv.DictReader(f):
                        last = row
                    if last and last.get("wall_time_s"):
                        self.offset_s = float(last["wall_time_s"])
            except Exception:
                # if anything odd happens, just start offset at 0 and keep appending
                self.offset_s = 0.0
        else:
            # (re)create file with header
            with open(self.path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.fieldnames)
                writer.writeheader()

        self.t0 = time.perf_counter()

    def append(self, global_step: int = None, epoch: float = None, loss: float = None, periodic_em: float = None):
        row = {
            "global_step": global_step if global_step is not None else "",
            "epoch": f"{epoch:.4f}" if isinstance(epoch, (int, float)) and epoch is not None else "",
            "loss": f"{loss:.6f}" if isinstance(loss, (int, float)) and loss is not None else "",
            "periodic_em": f"{periodic_em:.4f}" if isinstance(periodic_em, (int, float)) and periodic_em is not None else "",
            "wall_time_s": f"{(time.perf_counter() - self.t0):.2f}",
        }
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=self.fieldnames).writerow(row)


# ---------- Periodic EM during training ----------
class PeriodicEMCallback(TrainerCallback):
    """
    Runs EM evaluation every `every_n_logs` on_log() calls.
    Auto-tunes frequency at on_train_begin() to ensure at least `min_points` EM samples (default 10).
    Records EM into CSV and internal arrays for plotting.
    """
    def __init__(self, valid_examples: Dataset, valid_features: Dataset, eval_collator, csv_logger: CSVLogger,
                 every_n_logs: int = 2, min_points: int = 10):
        self.valid_examples = valid_examples
        self.valid_features = valid_features
        self.eval_collator = eval_collator
        self.csv = csv_logger

        self.user_every_n_logs = max(1, int(every_n_logs))  # user hint
        self.min_points = int(min_points)

        self._log_calls = 0
        self.trainer = None  # injected later

        # for plotting
        self.em_steps = []
        self.em_values = []

        # will be set at on_train_begin
        self.effective_every_n_logs = self.user_every_n_logs

    def on_train_begin(self, args, state, control, **kwargs):
        # auto-tune EM frequency to guarantee ≥ min_points
        try:
            # Estimate total log events = total_steps / logging_steps
            # Use trainer dataloader length (batches per epoch)
            dl_len = len(self.trainer.get_train_dataloader())
            steps_per_epoch = dl_len // max(1, args.gradient_accumulation_steps)
            total_steps = int(np.ceil(args.num_train_epochs * steps_per_epoch))
            total_log_events = max(1, total_steps // max(1, args.logging_steps))

            # Want at least min_points EM points → set every_n_logs so that total_log_events / every_n_logs ≥ min_points
            tuned = max(1, total_log_events // self.min_points)
            # take the larger cadence between user hint and tuned cadence to avoid being too frequent
            self.effective_every_n_logs = max(self.user_every_n_logs, tuned)
            logger.info(
                f"[PeriodicEM] steps/epoch={steps_per_epoch}, total_steps={total_steps}, "
                f"log_events≈{total_log_events}, every_n_logs(user={self.user_every_n_logs}, tuned={tuned}) "
                f"→ using {self.effective_every_n_logs}"
            )
        except Exception as e:
            logger.warning(f"[PeriodicEM] auto-tune failed ({e}); falling back to user every_n_logs={self.user_every_n_logs}")
            self.effective_every_n_logs = self.user_every_n_logs

    def on_log(self, args, state, control, logs=None, **kwargs):
        self._log_calls += 1
        if (self._log_calls % self.effective_every_n_logs) != 0:
            return
        if self.trainer is None:
            return

        # Temporarily switch to eval collator (dynamic padding)
        old_collator = self.trainer.data_collator
        self.trainer.data_collator = self.eval_collator

        try:
            raw = self.trainer.predict(self.valid_features)
            start_logits, end_logits = raw.predictions

            pred_text = postprocess_qa_predictions_fast(
                examples=self.valid_examples,
                features=self.valid_features,
                raw_predictions=(start_logits, end_logits),
            )
            gold_text = {
                ex_id: ans["text"][0]
                for ex_id, ans in zip(self.valid_examples["id"], self.valid_examples["answers"])
            }
            metrics = compute_em(pred_text, gold_text)
            em = float(metrics["exact_match"])

            # record
            step = int(state.global_step) if state.global_step is not None else 0
            epoch = float(state.epoch) if state.epoch is not None else 0.0
            self.em_steps.append(step)
            self.em_values.append(em)
            self.csv.append(global_step=step, epoch=epoch, loss=None, periodic_em=em)

            # also log into trainer history (shows as scalar in console)
            self.trainer.log({"periodic_em": em})

        finally:
            self.trainer.data_collator = old_collator


# ---------- Loss tracker + plotting ----------
class LossAndMetricTracker(TrainerCallback):
    """
    Collects training loss on on_log() and writes to CSV immediately.
    At end, draws two plots: loss_curve.png and em_curve.png (if any EM points).
    Ensures ≥10 points by plotting all collected; periodic EM is auto-tuned to meet the quota.
    """
    def __init__(self, outdir: str, csv_logger: CSVLogger, periodic_em_cb: PeriodicEMCallback):
        self.outdir = outdir
        self.csv = csv_logger
        self.em_cb = periodic_em_cb

        self.train_steps = []
        self.train_losses = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            step = int(state.global_step) if state.global_step is not None else 0
            loss_val = float(logs["loss"])
            epoch = float(state.epoch) if state.epoch is not None else 0.0

            self.train_steps.append(step)
            self.train_losses.append(loss_val)

            # write loss to CSV now
            self.csv.append(global_step=step, epoch=epoch, loss=loss_val, periodic_em=None)

    def on_train_end(self, args, state, control, **kwargs):
        os.makedirs(self.outdir, exist_ok=True)

        # Loss plot
        if self.train_steps and self.train_losses:
            plt.figure()
            plt.plot(self.train_steps, self.train_losses, linewidth=1.5)
            plt.xlabel("Global step")
            plt.ylabel("Training loss")
            plt.title("Training loss curve")
            path = os.path.join(self.outdir, "loss_curve.png")
            plt.savefig(path, bbox_inches="tight")
            plt.close()
            logger.info(f"[Plot] Saved training loss plot -> {path}")
        else:
            logger.warning("[Plot] No training loss points collected; loss plot skipped.")

        # EM plot
        if self.em_cb.em_steps and self.em_cb.em_values:
            plt.figure()
            plt.plot(self.em_cb.em_steps, self.em_cb.em_values, linewidth=1.5)
            plt.xlabel("Global step")
            plt.ylabel("EM")
            plt.title("Periodic EM during training")
            path = os.path.join(self.outdir, "em_curve.png")
            plt.savefig(path, bbox_inches="tight")
            plt.close()
            logger.info(f"[Plot] Saved EM plot -> {path}")
        else:
            logger.warning("[Plot] No EM points collected; EM plot skipped.")

def latest_checkpoint_path(base_dir: str):
    if not os.path.isdir(base_dir):
        return None
    ckpts = [d for d in os.listdir(base_dir) if re.match(r"^checkpoint-\d+$", d)]
    if not ckpts:
        return None
    ckpts.sort(key=lambda d: int(d.split("-")[-1]))
    return os.path.join(base_dir, ckpts[-1])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", type=str, default="hfl/chinese-macbert-base")
    ap.add_argument("--train_processed", type=str, required=True)
    ap.add_argument("--valid_processed", type=str, required=True)
    ap.add_argument("--output_dir", type=str, default="outputs/")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--logging_steps", type=int, default=50)
    ap.add_argument("--eval_every_n_logs", type=int, default=2,
                    help="Baseline: run compute_em every N on_log events (auto-tuned to ensure ≥10 points)")
    ap.add_argument("--resume_from", type=str, default=None,
                help="Existing run dir containing checkpoint-*; resume from its latest checkpoint.")


    # HPs
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--doc_stride", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--train_bs", type=int, default=8)
    ap.add_argument("--eval_bs", type=int, default=16)
    ap.add_argument("--fp16", action="store_true")
    args = ap.parse_args()

    # timestamped output dir & restore from existed checkpoint 
    start_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.resume_from:
        run_dir = args.resume_from if os.path.isdir(args.resume_from) else args.output_dir
    else:
        start_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = os.path.join(args.output_dir, f"{args.model_name}_{start_stamp}")
    os.makedirs(run_dir, exist_ok=True)
    print(run_dir)

    # Seed & components
    seed_everything(args.seed)
    tokenizer = get_tokenizer(args.model_name)
    model = AutoModelForQuestionAnswering.from_pretrained(args.model_name)

    # Datasets
    train_examples = build_hf_dataset_from_processed(args.train_processed)
    valid_examples = build_hf_dataset_from_processed(args.valid_processed)

    # Features
    train_features = train_examples.map(
        lambda batch: prepare_train_features(
            batch, tokenizer, max_length=args.max_length, doc_stride=args.doc_stride
        ),
        batched=True,
        remove_columns=train_examples.column_names,
        desc="Tokenizing train",
    )
    valid_features = valid_examples.map(
        lambda batch: prepare_validation_features(
            batch, tokenizer, max_length=args.max_length, doc_stride=args.doc_stride
        ),
        batched=True,
        remove_columns=valid_examples.column_names,
        desc="Tokenizing valid",
    )

    # Collator (dynamic padding for robustness/speed)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)

    # CSV logger
    csv_logger = CSVLogger(os.path.join(run_dir, "training_metrics.csv"), append=bool(args.resume_from))

    # Periodic EM callback (auto-tunes to guarantee ≥10 EM points)
    periodic_em = PeriodicEMCallback(
        valid_examples=valid_examples,
        valid_features=valid_features,
        eval_collator=data_collator,
        csv_logger=csv_logger,
        every_n_logs=args.eval_every_n_logs,
        min_points=10,
    )

    # Loss tracker (also writes loss to CSV and plots both loss & EM at end)
    tracker = LossAndMetricTracker(outdir=run_dir, csv_logger=csv_logger, periodic_em_cb=periodic_em)

    training_args = TrainingArguments(
        output_dir=run_dir,
        eval_strategy="epoch",                 # 4.50 prefers eval_strategy (not evaluation_strategy)
        learning_rate=args.lr,
        per_device_train_batch_size=args.train_bs,
        per_device_eval_batch_size=args.eval_bs,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        weight_decay=args.weight_decay,
        fp16=args.fp16,
        save_strategy="epoch",
        logging_steps=args.logging_steps,      # <= keep user control of loss logging density
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_features,
        eval_dataset=valid_features,
        processing_class=tokenizer,           
        data_collator=data_collator,
        callbacks=[tracker, periodic_em],
    )
    periodic_em.trainer = trainer  

    resume_ckpt = latest_checkpoint_path(run_dir if args.resume_from else run_dir)
    logger.info(f"Resuming from checkpoint: {resume_ckpt}" if resume_ckpt else "No checkpoint found; starting fresh.")
    trainer.train(resume_from_checkpoint=resume_ckpt)

    logger.info("Evaluating on validation set (final EM)...")
    raw_preds = trainer.predict(valid_features)
    start_logits, end_logits = raw_preds.predictions
    pred_text = postprocess_qa_predictions_fast(
        examples=valid_examples,
        features=valid_features,
        raw_predictions=(start_logits, end_logits),
    )
    gold_text = {ex_id: ans["text"][0] for ex_id, ans in zip(valid_examples["id"], valid_examples["answers"])}

    metrics = compute_em(pred_text, gold_text)
    logger.info(f"Validation metrics: EM={metrics['exact_match']:.2f}")

    # Save final model
    trainer.save_model(run_dir)
    tokenizer.save_pretrained(run_dir)
    logger.info(f"Saved model to -> {run_dir}")
    logger.info(f"Metrics CSV -> {os.path.join(run_dir, 'training_metrics.csv')}")
    logger.info("Done.")


if __name__ == "__main__":
    main()
