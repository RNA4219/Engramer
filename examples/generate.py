"""Run a one-fact memory demo with a pretrained causal LM."""

from tempfile import TemporaryDirectory

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from engramer import EngramAdapter


def main():
    model_id = "HuggingFaceTB/SmolLM2-135M"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    prompt = "The mascot of Blue Mountain is a"
    adapter = EngramAdapter.fit_texts([prompt + " penguin."], tokenizer)
    with TemporaryDirectory() as directory:
        adapter.save_pretrained(directory)
        restored = EngramAdapter.from_pretrained(directory, tokenizer=tokenizer)

    model = AutoModelForCausalLM.from_pretrained(model_id, use_safetensors=True).eval()
    inputs = tokenizer(prompt, return_tensors="pt")
    for name, processors in [("base", []), ("memory", [restored.logits_processor()])]:
        with torch.no_grad():
            ids = model.generate(
                **inputs,
                logits_processor=processors,
                renormalize_logits=True,
                do_sample=False,
                max_new_tokens=3,
                pad_token_id=tokenizer.eos_token_id,
            )
        print(f"{name}: {tokenizer.decode(ids[0], skip_special_tokens=True)}")


if __name__ == "__main__":
    main()
