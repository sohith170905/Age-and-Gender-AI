"""Local model adapter for the FastAPI endpoint, preserving app preprocessing contracts."""
from functools import lru_cache
import logging
import os
from pathlib import Path
import threading

import cv2
import numpy as np
from PIL import Image

from core.config import load_config
from core.model_registry import load_registry, resolve_model_path
from services.analysis import analyze_image_bytes, configure_tf_threads, get_cpu_thread_budget, inference_slot
from services.uploads import decode_image

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT)
REGISTRY = load_registry(ROOT)
LOGGER = logging.getLogger("agevision.api_engine")

_ENGINE_LOAD_LOCK = threading.Lock()
_DETECTOR_LOAD_LOCK = threading.Lock()
_EMOTION_LOAD_LOCK = threading.Lock()
_YUNET_LOCK = threading.Lock()


def active_model_id():
    requested = CONFIG.default_age_gender_model or REGISTRY.get("default_age_gender_model", "agevision_onnx")
    if requested not in ("agevision_onnx", "gra_net_compact"):
        requested = "agevision_onnx"
    if requested == "agevision_onnx" and not resolve_model_path(ROOT, REGISTRY["models"][requested]).is_file():
        requested = "gra_net_compact"
    return requested


@lru_cache(maxsize=2)
def _load_engine_cached(model_id):
    model = REGISTRY["models"][model_id]
    path = resolve_model_path(ROOT, model)
    if not path.is_file():
        raise RuntimeError("The selected local model is unavailable.")
    if model_id == "agevision_onnx":
        try:
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            options.intra_op_num_threads = get_cpu_thread_budget()
            options.inter_op_num_threads = 1
            session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
            inputs, outputs = session.get_inputs(), session.get_outputs()
        except Exception as exc:
            LOGGER.error("api_onnx_init_failed error_type=%s", type(exc).__name__)
            raise RuntimeError("AgeVision ONNX model could not be initialized.") from exc
        if len(inputs) != 1 or len(outputs) != 2:
            raise RuntimeError("AgeVision model input/output layout is unsupported.")
        return model_id, session, inputs[0].name
    try:
        import tensorflow as tf
        configure_tf_threads(tf)
        custom = {}
        try:
            from gra_net import _GatedBlend
            custom["_GatedBlend"] = _GatedBlend
        except Exception:
            pass
        loaded = tf.keras.models.load_model(path, compile=False, custom_objects=custom)
    except Exception as exc:
        LOGGER.error("api_gra_net_init_failed error_type=%s", type(exc).__name__)
        raise RuntimeError("The selected Keras model could not be initialized.") from exc
    return model_id, loaded, None


def load_engine(model_id):
    with _ENGINE_LOAD_LOCK:
        return _load_engine_cached(model_id)


@lru_cache(maxsize=1)
def _load_detector_cached():
    path = resolve_model_path(ROOT, REGISTRY["models"]["yunet"])
    if not path.is_file() or not hasattr(cv2, "FaceDetectorYN_create"):
        from face_detector import FaceDetector
        return FaceDetector()
    try:
        return cv2.FaceDetectorYN_create(str(path), "", (320, 320), 0.60, 0.30, 5000)
    except cv2.error as exc:
        LOGGER.warning("api_yunet_init_fallback error_type=%s", type(exc).__name__)
        from face_detector import FaceDetector
        return FaceDetector()


def load_detector():
    with _DETECTOR_LOAD_LOCK:
        return _load_detector_cached()


@lru_cache(maxsize=1)
def _load_emotion_assets_cached():
    from emotion.model_loader import load_emotion_assets

    try:
        return load_emotion_assets()
    except Exception as exc:
        LOGGER.error("api_emotion_init_failed error_type=%s", type(exc).__name__)
        raise RuntimeError("The local expression model could not be initialized.") from exc


def load_cached_emotion_assets():
    with _EMOTION_LOAD_LOCK:
        return _load_emotion_assets_cached()


MAX_DETECT_DIMENSION = 1600


def detect(image):
    detector = load_detector()
    if hasattr(detector, "setInputSize"):
        orig_w, orig_h = image.size
        if orig_w <= 0 or orig_h <= 0:
            return []
        max_dim = max(orig_w, orig_h)
        if max_dim > MAX_DETECT_DIMENSION:
            scale = float(MAX_DETECT_DIMENSION) / float(max_dim)
            det_w = max(2, int(round(orig_w * scale)))
            det_h = max(2, int(round(orig_h * scale)))
            det_img = image.resize((det_w, det_h), Image.Resampling.BILINEAR)
        else:
            det_w, det_h = orig_w, orig_h
            det_img = image
        rgb_det = det_img if det_img.mode == "RGB" else det_img.convert("RGB")
        bgr = cv2.cvtColor(np.asarray(rgb_det, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        try:
            with _YUNET_LOCK:
                detector.setInputSize((det_w, det_h))
                _, detections = detector.detect(bgr)
        except cv2.error as exc:
            LOGGER.warning("api_yunet_detect_failed error_type=%s", type(exc).__name__)
            return []
        if detections is None:
            return []
        inv_x = orig_w / float(det_w)
        inv_y = orig_h / float(det_h)
        boxes = []
        for row in detections:
            x = int(round(float(row[0]) * inv_x))
            y = int(round(float(row[1]) * inv_y))
            w = int(round(float(row[2]) * inv_x))
            h = int(round(float(row[3]) * inv_y))
            if float(row[14]) >= 0.60 and w >= 24 and h >= 24:
                boxes.append((max(0, x), max(0, y), min(w, orig_w - max(0, x)), min(h, orig_h - max(0, y))))
        boxes.sort(key=lambda box: (box[1], box[0]))
        return boxes
    return detector.detect(image)


def crop(image, box, padding=0.20):
    x, y, w, h = map(int, box)
    px, py = int(w * padding), int(h * padding)
    return image.crop((max(0, x-px), max(0, y-py), min(image.width, x+w+px), min(image.height, y+h+py)))


def predict(face, *, backend, source_image, bbox):
    model_id, model, input_name = load_engine(backend)
    if model_id == "agevision_onnx":
        face = crop(source_image, bbox, padding=0.10)
        resized = face.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
        pixels = np.asarray(resized, dtype=np.float32) / 255.0
        mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
        tensor = np.ascontiguousarray(((pixels - mean) / std).transpose(2, 0, 1)[None, ...])
        try:
            age_logits, gender_logits = model.run(None, {input_name: tensor})
        except Exception as exc:
            LOGGER.error("api_onnx_infer_failed error_type=%s", type(exc).__name__)
            raise RuntimeError("AgeVision ONNX inference failed.") from exc
        age_cumulative = 1.0 / (1.0 + np.exp(-np.clip(np.asarray(age_logits).reshape(1, -1)[0], -88, 88)))
        estimated = float(np.clip(age_cumulative.sum(), 0, 100))
        cumulative = np.minimum.accumulate(np.clip(age_cumulative, 0, 1))
        distribution = np.clip(np.concatenate(([1-cumulative[0]], cumulative[:-1]-cumulative[1:], [cumulative[-1]])), 0, 1)
        distribution /= max(float(distribution.sum()), 1e-12)
        age = int(round(estimated))
        lo, hi = max(0, age-5), min(100, age+5)
        logits = np.asarray(gender_logits, dtype=np.float32).reshape(1, -1)[0]
        probs = np.exp(logits - np.max(logits)); probs /= max(float(probs.sum()), 1e-12)
        gender_index = int(np.argmax(probs))
        return {"gender": "Male" if gender_index == 1 else "Female", "gender_confidence": round(float(probs[gender_index]*100), 1), "age": age, "age_raw": round(estimated, 2), "age_group": f"{(age//10)*10}-{min(99,(age//10)*10+9)}", "age_confidence": round(float(distribution[lo:hi+1].sum()*100), 1), "age_consistent": None}
    input_shape = getattr(model, "input_shape", (None, 32, 32, 3))
    if isinstance(input_shape, list):
        input_shape = input_shape[0]
    size = tuple(int(value) for value in input_shape[1:3])
    arr = np.asarray(face.convert("RGB").resize(size), dtype=np.float32)[None, ...] / 255.0
    try:
        outputs = model.predict(arr, verbose=0)
    except Exception as exc:
        LOGGER.error("api_gra_net_infer_failed error_type=%s", type(exc).__name__)
        raise RuntimeError("GRA_Net inference failed.") from exc
    gender_probs = np.nan_to_num(np.asarray(outputs[0][0], dtype=np.float32).reshape(-1), nan=0, posinf=0, neginf=0)
    gender_index = 1 if len(gender_probs) > 1 and float(gender_probs[1]) >= 0.32 else 0
    age_probs = np.nan_to_num(np.asarray(outputs[1][0], dtype=np.float32).reshape(-1), nan=0, posinf=0, neginf=0)
    class_index = int(np.argmax(age_probs)); low=class_index*10; high=low+9
    raw = float(np.nan_to_num(np.asarray(outputs[2]).reshape(-1)[0], nan=25, posinf=116, neginf=0))
    paper_head = "age_remainder" in getattr(model, "output_names", [])
    research_head = getattr(model, "name", "") == "ResearchAgeGenderMobileNetV3"
    if paper_head:
        estimated = low + float(np.clip(raw*9, 0, 9)); consistent=True
    elif research_head:
        estimated = float(np.clip(raw*116, 0, 116)); consistent=low <= estimated <= high
    else:
        estimated = float(np.clip(raw, 0, 116)); consistent=low <= estimated <= high
    age = int(np.clip(round(estimated), 0, 116))
    age_conf = min(float(age_probs[class_index]*100), 50.0) if not consistent else float(age_probs[class_index]*100)
    return {"gender": "Male" if gender_index == 0 else "Female", "gender_confidence": round(float(gender_probs[gender_index]*100),1), "age": age, "age_raw": round(estimated,2), "age_group": f"{(age//10)*10}-{(age//10)*10+9}", "age_confidence": round(age_conf,1), "age_consistent": consistent}


def analyze(image_bytes: bytes, include_emotion: bool = False):
    backend = active_model_id()
    # Allow serialized 1-vCPU multi-face queue waits (>60s when MAX_CONCURRENT=1) without premature timeout.
    with inference_slot(timeout_s=150.0):
        image, results, truncated = analyze_image_bytes(
            image_bytes, backend, decode=lambda data: decode_image(data, max_bytes=CONFIG.max_upload_bytes, max_pixels=CONFIG.max_image_pixels),
            detect=detect, crop=crop, predict=predict, max_faces=CONFIG.max_faces,
        )
        faces = []
        for box, prediction in results:
            faces.append({"bbox": {"x": box[0], "y": box[1], "width": box[2], "height": box[3]}, **prediction})
        if include_emotion and faces:
            from emotion.predictor import EmotionPredictor
            from emotion.tta import TTA5
            model, classes, digest = load_cached_emotion_assets()
            predictor = EmotionPredictor(model, classes, detect)
            emotions = predictor.predict(image, mode=TTA5, boxes=tuple(tuple(face["bbox"][key] for key in ("x", "y", "width", "height")) for face in faces))
            for face, emotion in zip(faces, emotions):
                top3 = sorted(emotion["probabilities"].items(), key=lambda item: item[1], reverse=True)[:3]
                face["expression"] = {
                    "label": emotion["emotion"],
                    "confidence": emotion["confidence"],
                    "top3": [{"label": label, "confidence": round(float(probability) * 100, 2)} for label, probability in top3],
                }
            expression_digest = digest
        else:
            expression_digest = None
        return {"model": REGISTRY["models"][backend]["display_name"], "model_version": REGISTRY["models"][backend]["version"], "face_count": len(faces), "truncated": truncated, "faces": faces, "expression_model": "Expression Model v1" if include_emotion else None, "expression_sha256": expression_digest}
