"""Frozen iterative vec2text baseline. Imports functions only; vec2text_minimal is untouched."""

from __future__ import annotations

import torch

from decision_model.config import DEVICE, teacher_config
from vec2text_minimal.vec2text import invert_embeddings, load_corrector
from vec2text_minimal.vec2text.models import CorrectorEncoderModel, InversionModel


def load_teacher(device: str = DEVICE):
    inversion = InversionModel.from_pretrained(teacher_config.inversion_model).to(
        device
    )
    corrector = CorrectorEncoderModel.from_pretrained(
        teacher_config.corrector_model
    ).to(device)
    return load_corrector(inversion, corrector)


@torch.no_grad()
def teacher_reconstruct(embeddings: torch.Tensor, corrector) -> list[str]:
    """embeddings: [B, 768]. Returns one reconstructed string per row."""
    return [
        invert_embeddings(
            e.unsqueeze(0), corrector=corrector, num_steps=teacher_config.num_steps
        )[0].strip()
        for e in embeddings
    ]
