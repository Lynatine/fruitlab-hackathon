"""Verify orange proposals with the frozen CLIP ViT-B/32 image encoder."""

from math import ceil, floor

import clip
import torch
from torch.nn.functional import normalize

from fruitlab.core import NAMES, sha256


CHECKPOINT_SHA256 = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
ORANGE = NAMES.index("orange")
MARGIN = .03
PROMPTS = {
    "whole_orange": ["a photo of a whole orange fruit with intact peel", "a photo of an uncut sweet orange fruit"],
    "lemon": ["a photo of a whole yellow lemon", "a photo of a lemon fruit"],
    "cut_citrus": ["a photo of sliced citrus fruit showing the inside", "a photo of a cut half of an orange or a grapefruit"],
    "grapefruit": ["a photo of a whole grapefruit fruit", "a photo of an uncut grapefruit"],
    "mandarin": ["a photo of a mandarin or tangerine fruit", "a photo of a whole small clementine fruit"],
    "other": ["a crop of food or an object that is not a citrus fruit", "a photo of other fruit or vegetables"],
}


class OrangeCLIPVerifier:
    @torch.inference_mode()
    def __init__(self, path):
        if sha256(path) != CHECKPOINT_SHA256:
            raise ValueError("Expected the official CLIP ViT-B/32 checkpoint.")
        self.model, self.encode = clip.load(str(path), device="cpu")
        tokens = clip.tokenize([text for texts in PROMPTS.values() for text in texts])
        vectors = normalize(self.model.encode_text(tokens).float())
        self.text = normalize(torch.stack([group.mean(0) for group in vectors.split([len(v) for v in PROMPTS.values()])]))
        self.config = {"sha256": CHECKPOINT_SHA256, "margin": MARGIN, "prompts": PROMPTS, "crop_padding": .12}

    @torch.inference_mode()
    def filter(self, photo, boxes):
        crops, indexes = [], []
        for i, box in enumerate(boxes):
            if box.category != ORANGE:
                continue
            x, y, u, v = box.xyxy
            dx, dy = .12 * (u - x), .12 * (v - y)
            view = photo.crop((max(0, floor(x - dx)), max(0, floor(y - dy)),
                               min(photo.width, ceil(u + dx)), min(photo.height, ceil(v + dy))))
            crops.append(self.encode(view))
            indexes.append(i)
        if not crops:
            return boxes, []
        scores = normalize(self.model.encode_image(torch.stack(crops)).float()) @ self.text.T
        vetoed = set()
        decisions = []
        for index, values in zip(indexes, scores.tolist()):
            opponent = max(range(1, len(values)), key=values.__getitem__)
            margin = values[opponent] - values[0]
            if margin > MARGIN:
                vetoed.add(index)
            decisions.append({"box_index": index, "alternative": tuple(PROMPTS)[opponent],
                              "margin": margin, "vetoed": index in vetoed})
        return [box for i, box in enumerate(boxes) if i not in vetoed], decisions
