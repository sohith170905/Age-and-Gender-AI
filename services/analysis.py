"""Shared in-memory orchestration for uploaded image analysis."""
from contextlib import contextmanager
import os
import threading
import time
from typing import Callable

_SEMAPHORE_LOCK = threading.Lock()
_INFERENCE_SEMAPHORE: threading.BoundedSemaphore | None = None
_SEMAPHORE_LIMIT: int | None = None


def get_cpu_thread_budget() -> int:
    """Return adaptive intra-op CPU threads shared across ONNX Runtime and TensorFlow."""
    raw = os.environ.get("AGEVISION_CPU_THREADS", "")
    if raw.strip():
        try:
            return max(1, min(4, int(raw)))
        except ValueError:
            pass
    cores = os.cpu_count() or 1
    return max(1, min(4, cores))


def configure_tf_threads(tf_module) -> None:
    """Configure TensorFlow CPU parallelism before execution without overriding active runtimes."""
    threads = get_cpu_thread_budget()
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", str(threads))
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    try:
        tf_module.config.threading.set_intra_op_parallelism_threads(threads)
        tf_module.config.threading.set_inter_op_parallelism_threads(1)
    except (RuntimeError, ValueError):
        pass


def get_inference_semaphore(max_concurrent: int | None = None) -> threading.BoundedSemaphore:
    """Return a process-wide semaphore capping simultaneous CPU-heavy inference."""
    global _INFERENCE_SEMAPHORE, _SEMAPHORE_LIMIT
    if max_concurrent is None:
        raw = os.environ.get("AGEVISION_MAX_CONCURRENT_INFERENCE", "2")
        try:
            max_concurrent = int(raw)
        except ValueError:
            max_concurrent = 2
    limit = max(1, min(4, int(max_concurrent)))
    with _SEMAPHORE_LOCK:
        if _INFERENCE_SEMAPHORE is None or _SEMAPHORE_LIMIT != limit:
            _INFERENCE_SEMAPHORE = threading.BoundedSemaphore(limit)
            _SEMAPHORE_LIMIT = limit
        return _INFERENCE_SEMAPHORE


@contextmanager
def inference_slot(timeout_s: float | None = None):
    """Acquire an inference concurrency slot or raise TimeoutError if expired."""
    sem = get_inference_semaphore()
    acquired = sem.acquire(timeout=timeout_s) if timeout_s is not None else sem.acquire()
    if not acquired:
        raise TimeoutError("Server is busy processing other requests. Please retry in a moment.")
    try:
        yield
    finally:
        sem.release()


def analyze_image_bytes(image_bytes: bytes, backend: str, *, decode: Callable, detect: Callable,
                        crop: Callable, predict: Callable, max_faces: int = 80):
    """Run the existing detector and predictor callbacks without persisting image data."""
    decode_started = time.perf_counter()
    image = decode(image_bytes)
    decode_ms = (time.perf_counter() - decode_started) * 1000.0
    detection_started = time.perf_counter()
    boxes = list(detect(image))
    detection_ms = (time.perf_counter() - detection_started) * 1000.0
    truncated = len(boxes) > max_faces
    boxes = boxes[:max_faces]
    results = []
    for box in boxes:
        face_started = time.perf_counter()
        face_crop = crop(image, box, padding=0.20)
        prediction = predict(face_crop, backend=backend, source_image=image, bbox=box)
        face_ms = (time.perf_counter() - face_started) * 1000.0
        if prediction is not None:
            prediction = dict(prediction)
            prediction["timing_ms"] = {"decode": round(decode_ms, 2), "detection": round(detection_ms, 2), "face_crop_and_prediction": round(face_ms, 2)}
            results.append((tuple(box), prediction))
    return image, tuple(results), truncated
