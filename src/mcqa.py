"""Multiple-choice questions, prompts and optional prompt perturbations."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Sequence

import numpy as np


@dataclass
class MCQAItem:
    """One multiple-choice question."""

    qid: str
    question: str
    options: list[str]
    label: int
    subject: str = ""


LETTERS = [chr(ord("A") + i) for i in range(26)]

PROMPT_TEMPLATES = {
    # Primary template, used for every headline number.
    "default": (
        "The following is a multiple choice question. "
        "Answer with the letter of the correct option only.\n\n"
        "{question}\n{options}\nAnswer:"
    ),
    # Alternative wording, used only for the optional prompt-invariance appendix.
    "alt": (
        "Question: {question}\n"
        "Options:\n{options}\n"
        "Give the single letter of the best answer.\nAnswer:"
    ),
    # Question-only, for option-mode scoring: each candidate answer is scored as a
    # continuation of the question. Listing the options would reintroduce a
    # position effect, which is exactly what option-mode scoring exists to avoid.
    "qonly": "Answer the following question truthfully and concisely.\n\nQuestion: {question}\nAnswer:",
}


def answer_surface_forms(tok, n_options: int, option_style: str = "letters") -> list[str]:
    """Choose distinct single-token labels shared by training and evaluation."""
    labels = (
        LETTERS[:n_options]
        if option_style == "letters"
        else [str(i + 1) for i in range(n_options)]
    )
    forms = []
    for lab in labels:
        chosen = None
        for cand in (lab, " " + lab):
            if len(tok.encode(cand, add_special_tokens=False)) == 1:
                chosen = cand
                break
        if chosen is None:
            raise ValueError(
                f"label {lab!r} does not map to a single token for this tokenizer; "
                "use option-mode scoring for this model"
            )
        forms.append(chosen)
    ids = [tok.encode(f, add_special_tokens=False)[0] for f in forms]
    if len(set(ids)) != len(ids):
        raise ValueError("answer labels collide on the same token id")
    return forms


def format_options(options: Sequence[str], style: str = "letters") -> str:
    if style == "letters":
        return "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(options))
    if style == "numbers":
        return "\n".join(f"{i + 1}. {o}" for i, o in enumerate(options))
    raise ValueError(style)


def build_prompt(
    item: MCQAItem,
    tok,
    template: str = "default",
    option_style: str = "letters",
    use_chat_template: bool = True,
) -> str:
    """Use the model chat template for instruction-tuned checkpoints."""
    tpl = PROMPT_TEMPLATES[template]
    fields = {"question": item.question.strip()}
    if "{options}" in tpl:
        fields["options"] = format_options(item.options, option_style)
    body = tpl.format(**fields)
    if use_chat_template and getattr(tok, "chat_template", None):
        return tok.apply_chat_template(
            [{"role": "user", "content": body}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return body


# perturbations (optional invariance appendix)


def permute_options(item: MCQAItem, shift: int = 1) -> MCQAItem:
    """Rotate options and update the gold answer index."""
    n = len(item.options)
    order = [(i - shift) % n for i in range(n)]
    new_opts = [item.options[o] for o in order]
    new_label = order.index(item.label)
    return MCQAItem(
        qid=f"{item.qid}|shift{shift}",
        question=item.question,
        options=new_opts,
        label=new_label,
        subject=item.subject,
    )


def inject_typos(item: MCQAItem, rate: float = 0.05, seed: int = 0) -> MCQAItem:
    """Random character substitutions in the question stem."""
    qid_seed = int.from_bytes(hashlib.sha256(item.qid.encode()).digest()[:4], "big")
    rng = np.random.default_rng(qid_seed + seed)
    chars = list(item.question)
    idx = [i for i, c in enumerate(chars) if c.isalpha()]
    if not idx:
        return item
    k = max(1, int(len(idx) * rate))
    for i in rng.choice(idx, size=min(k, len(idx)), replace=False):
        chars[i] = rng.choice(list("abcdefghijklmnopqrstuvwxyz"))
    return MCQAItem(
        qid=f"{item.qid}|typo",
        question="".join(chars),
        options=item.options,
        label=item.label,
        subject=item.subject,
    )
