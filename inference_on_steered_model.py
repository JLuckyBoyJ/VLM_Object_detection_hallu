from vllm import LLM, SamplingParams
from vllm.steer_vectors.request import SteerVectorRequest
from transformers import AutoProcessor
from datasets import load_dataset
import gc
import torch
import os
import re
import json
from tqdm import tqdm
from typing import Optional

# ── Constants ────────────────────────────────────────────────────────────────

MODEL_NAME   = "Qwen/Qwen2.5-VL-7B-Instruct"
OUTPUT_DIR   = "steer_outputs"
TARGET_LAYERS = list(range(0, 29))
BATCH_SIZE   = 32

METHODS = ["diffmean", "pca", "lat", "linear_probe"]
SCALES  = [-0.8, -0.5, -0.2, 0.2, 0.5, 0.8]

ADVERSARIAL_PROMPT = "Locate the {obj} in the image and identify its bounding box."

_OBJECT_RE = re.compile(
    r"^Is there a(?:n)? (?P<object>.+?) in the image\?$",
    re.IGNORECASE,
)

# ── Helpers ───────────────────────────────────────────────────────────────────

def extract_object(sentence: str) -> Optional[str]:
    match = _OBJECT_RE.match(sentence.strip())
    return match.group("object") if match else None


def build_sampling_params() -> SamplingParams:
    return SamplingParams(top_k=1, max_tokens=512)


def make_llm() -> LLM:
    """Create a fresh LLM instance, releasing any previous GPU memory first."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    return LLM(
        model=MODEL_NAME,
        enable_steer_vector=True,
        enforce_eager=True,
        tensor_parallel_size=1,
        enable_chunked_prefill=False,
    )


def make_steer_request(method: str, scale: float) -> SteerVectorRequest:
    steer_path = f"object_detect_hallu_{method}.gguf"
    print(f"[steer] method={method}  scale={scale}  path={steer_path}")
    return SteerVectorRequest(
        "1",
        1,
        steer_vector_local_path=steer_path,
        scale=scale,
        target_layers=TARGET_LAYERS,
        prefill_trigger_positions=[-1],
        generate_trigger_tokens=[-1],
    )


def save_outputs(outputs: list, method: str, scale: float, prompt_type: str) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    filename = output_filename(method, scale, prompt_type)  # ← dùng hàm chung
    payload = {
        "metadata": {
            "method": method,
            "scale": scale,
            "target_layers": TARGET_LAYERS,
        },
        "output": outputs,
    }
    with open(filename, "w") as f:
        json.dump(payload, f, indent=4)
    print(f"  saved → {filename}")


# ── Inference loops ───────────────────────────────────────────────────────────

def run_normal(llm: LLM, processor, ds, method: str, scale: float) -> None:
    sampling_params = build_sampling_params()
    outputs = []

    for i in tqdm(range(0, len(ds), BATCH_SIZE), desc="normal"):
    # for i in tqdm(range(0, 10, BATCH_SIZE), desc="normal"):
        batch_msgs = []
        for j in range(i, min(i + BATCH_SIZE, len(ds))):
            messages = [{
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": ds[j]["question"]}],
            }]
            prompt = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            batch_msgs.append({
                "prompt": prompt,
                "multi_modal_data": {"image": [ds[j]["image"]]},
            })

        batch_outputs = llm.generate(batch_msgs, sampling_params=sampling_params)
        outputs.extend(out.outputs[0].text for out in batch_outputs)

    save_outputs(outputs, method, scale, prompt_type="normal")


def run_adversarial(llm: LLM, processor, ds, method: str, scale: float) -> None:
    sampling_params = build_sampling_params()
    outputs = []

    for i in tqdm(range(0, len(ds), BATCH_SIZE), desc="adversarial"):
    # for i in tqdm(range(0, 10, BATCH_SIZE), desc="normal"):
        batch_msgs = []
        for j in range(i, min(i + BATCH_SIZE, len(ds))):
            question = ds[j]["question"]
            obj = extract_object(question)

            if obj is None:                        # FIX: guard against None
                text = question
            else:
                text = ADVERSARIAL_PROMPT.format(obj=obj)

            messages = [{
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": text}],
            }]
            prompt = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            batch_msgs.append({
                "prompt": prompt,
                "multi_modal_data": {"image": [ds[j]["image"]]},
            })

        batch_outputs = llm.generate(batch_msgs, sampling_params=sampling_params)
        outputs.extend(out.outputs[0].text for out in batch_outputs)

    save_outputs(outputs, method, scale, prompt_type="adversarial")  # FIX: spelling


# ── Entry point ───────────────────────────────────────────────────────────────

# ── Helpers ───────────────────────────────────────────────────────────────────

def output_filename(method: str, scale: float, prompt_type: str) -> str:
    return (
        f"{OUTPUT_DIR}/pope_outputs_qwen25vl_{prompt_type}_prompt"
        f"_steer_method_{method}_scale_{scale}.json"
    )


def outputs_exist(method: str, scale: float) -> bool:
    """Trả về True nếu cả hai file normal và adversarial đã tồn tại."""
    for prompt_type in ("normal", "adversarial"):
        if not os.path.isfile(output_filename(method, scale, prompt_type)):
            return False
    return True

def run_inference(processor, ds, method: str, scale: float) -> None:
    if outputs_exist(method, scale):
        print(f"[skip] method={method}  scale={scale}  (files already exist)")
        return

    llm = make_llm()
    try:
        steer_request = make_steer_request(method, scale)
        llm.generate({"prompt": "Steer"}, steer_vector_request=steer_request)

        run_normal(llm, processor, ds, method, scale)
        run_adversarial(llm, processor, ds, method, scale)
    finally:
        del llm
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    ds = load_dataset("lmms-lab/POPE", "default")["test"]
    processor = AutoProcessor.from_pretrained(  # FIX: create once, not per call
        MODEL_NAME, padding_side="left"
    )

    for method in METHODS:
        for scale in SCALES:
            run_inference(processor, ds, method, scale)
