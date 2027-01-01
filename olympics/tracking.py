"""Thin Weights & Biases layer shared by training and the live app.

Mode: WANDB_MODE if set, else "online" when WANDB_API_KEY exists, else "offline"
(runs are stored in ./wandb and can be uploaded later with `wandb sync`).
"""
import csv
import os
import threading
import time
from collections import deque

import numpy as np
import wandb

PROJECT = os.environ.get("WANDB_PROJECT", "paris-2024-olympics")
ENTITY = os.environ.get("WANDB_ENTITY") or None
MODEL_NAME = "medal-predictor"


def mode():
    return os.environ.get("WANDB_MODE") or ("online" if os.environ.get("WANDB_API_KEY") else "offline")


def start(job_type, name=None, config=None, group=None):
    return wandb.init(project=PROJECT, entity=ENTITY, mode=mode(), job_type=job_type, name=name,
                      group=group, config=config, reinit="finish_previous")


def psi(expected, actual, edges):
    """Population Stability Index. <0.1 stable, 0.1-0.25 moderate, >0.25 strong shift."""
    def share(x):
        h = np.histogram(np.clip(x, edges[0], edges[-1]), bins=edges)[0] + 0.5
        return h / h.sum()
    p, q = share(expected), share(actual)
    return float(np.sum((q - p) * np.log(q / p)))


class InferenceMonitor:
    """Logs every prediction (inputs, output, latency) and user feedback to W&B and a local CSV.

    A W&B problem never breaks a prediction: the error is kept and shown in the app.
    """
    MIN_PSI = 20

    def __init__(self, reference, log_path, model_version):
        self.reference = np.asarray(reference, float)
        self.edges = np.linspace(0, max(0.5, float(self.reference.max())), 11)
        self.rows, self.scores = deque(maxlen=500), deque(maxlen=500)
        self.votes = {"up": 0, "down": 0}
        self.count, self.log_path, self.version = 0, log_path, model_version
        self.lock, self.run, self.error = threading.Lock(), None, None

    def _log(self, payload):
        try:
            if self.run is None:
                self.run = start("inference-monitoring", name=time.strftime("app-%Y%m%d-%H%M%S"),
                                 config={"model_version": self.version})
            self.run.log(payload)
        except Exception as exc:  # monitoring must not take the app down
            self.error = f"{type(exc).__name__}: {exc}"

    def _append(self, row):
        new = not self.log_path.exists()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", newline="", encoding="utf-8") as f:
            out = csv.writer(f)
            if new:
                out.writerow(["time", "kind", "prediction_id", "detail", "probability", "latency_ms"])
            out.writerow(row)

    def drift(self):
        return psi(self.reference, self.scores, self.edges) if len(self.scores) >= self.MIN_PSI else None

    def prediction(self, inputs, probability, latency_ms):
        with self.lock:
            self.count += 1
            pid, now = self.count, time.strftime("%Y-%m-%d %H:%M:%S")
            self.scores.append(probability)
            self.rows.appendleft({"#": pid, "time": now, **inputs, "probability": round(probability, 3),
                                  "latency_ms": round(latency_ms, 1)})
            payload = {"inference/id": pid, "inference/probability": probability, "inference/latency_ms": latency_ms,
                       "inference/distribution": wandb.Histogram(list(self.scores)),
                       **{f"input/{k}": v for k, v in inputs.items() if v is not None}}
            shift = self.drift()
            if shift is not None:
                payload["inference/psi"] = shift
            self._log(payload)
            self._append([now, "prediction", pid, str(inputs), round(probability, 4), round(latency_ms, 1)])
            return pid

    def feedback(self, pid, helpful):
        with self.lock:
            self.votes["up" if helpful else "down"] += 1
            total = sum(self.votes.values())
            self._log({"feedback/prediction_id": pid, "feedback/helpful": int(helpful),
                       "feedback/helpful_rate": self.votes["up"] / total})
            self._append([time.strftime("%Y-%m-%d %H:%M:%S"), "feedback", pid, "up" if helpful else "down", "", ""])
