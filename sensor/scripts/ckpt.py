"""
Kayipsiz durdur / surdur: tek egitim kosusunun kontrol noktasi.

- Her epok sonunda atomik yazim (gecici dosya + fsync + yeniden adlandirma). Ani kapanmada en cok bir epok kaybolur.
- SIGTERM / SIGINT: suren parti biter, durum (epok ortasi dahil) yazilir, surec RESUME_EXIT (75) koduyla cikar. Ikinci sinyal hemen oldurur.
- Ayni komut kaldigi yerden surer. Farkli ayar ya da veriyle yazilmis kontrol noktasi REDDEDILIR (`fingerprint`).
- Ayni kosuyu iki surec yazamaz: `<yol>.lock` uzerinde flock. Surec olurse kilidi isletim sistemi birakir (bayat kilit olmaz).
  flock yerel diskte guvenilirdir; ag diskinde denenmedi.
"""
import fcntl
import hashlib
import json
import os
import random
import signal
import threading
import time
from pathlib import Path

import numpy as np

RESUME_EXIT = 75                                  # EX_TEMPFAIL: hata degil, "surdur"
VERSION = 1


class Busy(RuntimeError):
    """Kosunun canli bir sahibi var."""


def atomic_write(path, write):
    """write(dosya) ikili kipte; yarim dosya hicbir zaman `path` adiyla gorunmez."""
    path = Path(path)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    try:
        with open(tmp, "wb") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def fingerprint(**kw):
    return hashlib.sha256(json.dumps(kw, sort_keys=True, default=str).encode()).hexdigest()


def rng_state():
    import torch
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng_state(s):
    import torch
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if s["cuda"] is not None:
        if not torch.cuda.is_available() or len(s["cuda"]) != torch.cuda.device_count():
            raise RuntimeError("kontrol noktasi baska sayida GPU ile yazilmis: CUDA_VISIBLE_DEVICES ayni sayida olmali")
        torch.cuda.set_rng_state_all(s["cuda"])


class Checkpoint:
    """with Checkpoint(yol) as ck: train_gnn(..., ckpt=ck)"""

    def __init__(self, path):
        self.path = Path(path)
        self.stop = False
        self.resumes, self.elapsed = 0, 0.0
        self._old = {}

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = open(self.path.with_name(self.path.name + ".lock"), "a")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self._lock.close()
            raise Busy(f"{self.path}: baska bir surec bu kosuyu yurutuyor") from None
        if threading.current_thread() is threading.main_thread():
            self._old = {s: signal.signal(s, self._on_signal) for s in (signal.SIGTERM, signal.SIGINT)}
        self._t0 = time.time()
        return self

    def __exit__(self, *exc):
        for s, h in self._old.items():
            signal.signal(s, h)
        self._lock.close()

    def _on_signal(self, num, frame):
        self.stop = True
        signal.signal(num, signal.SIG_DFL)

    def save(self, state, fp):
        import torch
        blob = dict(state, version=VERSION, fp=fp, rng=rng_state(), resumes=self.resumes,
                    elapsed=self.elapsed + time.time() - self._t0)
        atomic_write(self.path, lambda f: torch.save(blob, f))

    def load(self, fp):
        """Durum ya da None. Yalniz kendi yazdigimiz dosya acilir (pickle)."""
        import torch
        if not self.path.exists():
            return None
        s = torch.load(self.path, map_location="cpu", weights_only=False)
        if s.get("version") != VERSION or s["fp"] != fp:
            raise RuntimeError(f"{self.path}: kontrol noktasi baska ayar, veri ya da surumle yazilmis; silinmeden surdurulmez")
        self.resumes, self.elapsed = s["resumes"] + 1, s["elapsed"]
        return s

    def exit(self):
        print(f"  durduruldu, surdurulebilir: {self.path}", flush=True)
        raise SystemExit(RESUME_EXIT)
