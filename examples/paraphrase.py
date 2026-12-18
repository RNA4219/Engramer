"""First-token prompt retrieval with a saved Engramer memory and Transformers."""

from tempfile import TemporaryDirectory

from transformers import AutoModelForCausalLM, AutoTokenizer

from engramer import EngramAdapter, MiniLMEncoder, PromptIndex


def main():
    name = "HuggingFaceTB/SmolLM2-135M"
    tok = AutoTokenizer.from_pretrained(name)
    encoder = MiniLMEncoder()
    prompts = ["The badge for office 042 is", "The badge for office 043 is"]
    memory = EngramAdapter.fit_texts([prompts[0] + " green", prompts[1] + " red"], tok)
    index = PromptIndex.fit(
        prompts,
        tok,
        encoder=encoder,
        aliases={
            0: ["What color is the badge for office 042?"],
            1: ["What color is the badge for office 043?"],
        },
    )
    with TemporaryDirectory() as path:
        memory.save_pretrained(path)
        index.save_pretrained(path)
        memory = EngramAdapter.from_pretrained(path, tokenizer=tok)
        index = PromptIndex.from_pretrained(path, tokenizer=tok, encoder=encoder)

    model = AutoModelForCausalLM.from_pretrained(name, use_safetensors=True).eval()
    for question in [
        "Office 042 has a badge colored",
        "Office 043 has a badge colored",
        "The rent for office 042 is",
        "The badge for office 999 is",
    ]:
        inputs = tok(question, return_tensors="pt")
        processor = index.logits_processor(memory, inputs.input_ids, tokenizer=tok)
        output = model.generate(
            **inputs,
            logits_processor=[processor],
            max_new_tokens=1,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
        print(f"{question} -> {tok.decode(output[0, -1:])!r}")


if __name__ == "__main__":
    main()
