"""Open-vocabulary glasses detectors (env ``perc``: torch + transformers, imported lazily).

Both run on the CPU by default and return every box down to their ``floor`` score after a
class-agnostic non-maximum suppression (IoU 0.5), at most ``MAX_BOXES`` per image, so that the
score threshold can be chosen afterwards (``homeseek.detection_eval.choose_threshold``).
Without the suppression OWLv2 returns many near-identical boxes per object, and every one of
them would count as a false positive on an empty view.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from homeseek.detection_eval import Box

PROMPTS = ["glasses", "eyeglasses", "sunglasses"]
NMS_IOU = 0.5
MAX_BOXES = 50


class Detector(Protocol):
    name: str

    def detect(self, rgb: np.ndarray, prompts: list[str]) -> list[Box]: ...


def _boxes(boxes, scores, labels: list[str], width: int, height: int) -> list[Box]:
    """Clip to the image, suppress overlaps and turn into ``Box`` es, best first."""
    import torch
    from torchvision.ops import nms

    if len(scores) == 0:
        return []
    boxes = boxes.clone().float()
    boxes[:, 0::2] = boxes[:, 0::2].clamp(0, width)
    boxes[:, 1::2] = boxes[:, 1::2].clamp(0, height)
    ok = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    idx = torch.nonzero(ok).flatten()
    keep = idx[nms(boxes[idx], scores[idx].float(), NMS_IOU)][:MAX_BOXES]
    return [Box(*(round(float(v), 2) for v in boxes[i]), round(float(scores[i]), 5), labels[i])
            for i in keep.tolist()]


class Owlv2Detector:
    def __init__(self, model_id: str = "google/owlv2-base-patch16-ensemble",
                 floor: float = 0.02, device: str = "cpu"):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.name, self.model_id, self.floor, self.device = "owlv2", model_id, floor, device
        self.processor = Owlv2Processor.from_pretrained(model_id)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id).to(device).eval()
        self._torch = torch

    def detect(self, rgb: np.ndarray, prompts: list[str]) -> list[Box]:
        from PIL import Image

        h, w = rgb.shape[:2]
        inputs = self.processor(text=[prompts], images=Image.fromarray(rgb),
                                return_tensors="pt").to(self.device)
        with self._torch.inference_mode():
            out = self.model(**inputs)
        # OWLv2 pads the image to a square at the bottom and right: scale by the long side
        side = max(h, w)
        res = self.processor.post_process_grounded_object_detection(
            out, threshold=self.floor, target_sizes=[(side, side)])[0]
        labels = [prompts[int(i)] for i in res["labels"]]
        return _boxes(res["boxes"], res["scores"], labels, w, h)


class GroundingDinoDetector:
    def __init__(self, model_id: str = "IDEA-Research/grounding-dino-tiny",
                 floor: float = 0.05, device: str = "cpu"):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.name, self.model_id, self.floor, self.device = "grounding_dino", model_id, floor, \
            device
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(
            device).eval()
        self._torch = torch

    def detect(self, rgb: np.ndarray, prompts: list[str]) -> list[Box]:
        from PIL import Image

        h, w = rgb.shape[:2]
        text = " ".join(p.lower().rstrip(".") + "." for p in prompts)
        inputs = self.processor(images=Image.fromarray(rgb), text=text,
                                return_tensors="pt").to(self.device)
        with self._torch.inference_mode():
            out = self.model(**inputs)
        res = self.processor.post_process_grounded_object_detection(
            out, inputs.input_ids, threshold=self.floor, text_threshold=self.floor,
            target_sizes=[(h, w)])[0]
        labels = [str(x) for x in res.get("text_labels", res.get("labels"))]
        return _boxes(res["boxes"], res["scores"], labels, w, h)


DETECTORS = {"owlv2": Owlv2Detector, "grounding_dino": GroundingDinoDetector}
