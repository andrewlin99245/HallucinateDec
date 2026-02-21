#!/usr/bin/env python3
"""
Inference script for DeSTA2.5 using MMAU formatting and parsing.
- Uses the same multiple-choice prompt formatting and letter-based parsing as MMAU_Qwen_inf.py
- Generates with DeSTA2.5 Audio model and saves JSON results
"""

import argparse
import json
import os
import re
from typing import List, Tuple

from tqdm import tqdm
from desta import DeSTA25AudioModel


def format_multiple_choice_prompt(question: str, choices: List[str]) -> str:
    """Format a multiple-choice question with lettered options."""
    choice_lines = []
    for i, choice in enumerate(choices):
        letter = chr(ord("A") + i)
        choice_lines.append(f"{letter}. {choice}")
    return f"{question}\n\n" + "\n".join(choice_lines)


def build_modified_prompt(question: str, choices: List[str]) -> Tuple[str, str]:
    """Return (formatted_prompt, modified_prompt_with_instruction)."""
    formatted_prompt = format_multiple_choice_prompt(question, choices)
    option_letters = "/".join([chr(ord("A") + i) for i in range(len(choices))])
    modified_prompt = (
        f"{formatted_prompt}\n"
        f"Answer with ONLY the option letter ({option_letters})."
    )
    return formatted_prompt, modified_prompt


def parse_response_to_choice(response: str, choices: List[str]) -> Tuple[str, str]:
    """
    Parse the model response to extract the chosen option letter and corresponding choice text.
    Returns (chosen_letter, mapped_choice_text).
    """
    response_clean = response.strip().upper()
    valid_letters = [chr(ord("A") + i) for i in range(len(choices))]
    chosen_choice = None

    # First try: exact single-letter match
    if response_clean in valid_letters:
        chosen_choice = response_clean
    else:
        letters_union = "".join(valid_letters)
        choice_patterns = [
            rf"^\(([{letters_union}])\)\.?\s*",     # (A). or (A)
            rf"^([{letters_union}])\.?\s+\w+",      # A. man or A man
            rf"^([{letters_union}])\)\s*",          # A) something
            rf"^\(([{letters_union}])\)",           # (A)
            rf"^([{letters_union}])\.",             # A.
            rf"^([{letters_union}])$",              # A
            rf"\b([{letters_union}])\b",            # standalone letter
        ]
        for pattern in choice_patterns:
            match = re.search(pattern, response_clean)
            if match:
                chosen_choice = match.group(1)
                break

    # Fallback: search for choice text
    if chosen_choice is None:
        response_lower = response.lower()
        for i, choice in enumerate(choices):
            if choice.lower() in response_lower:
                chosen_choice = chr(ord("A") + i)
                break

    # Final fallback: default to first choice
    if chosen_choice is None:
        chosen_choice = "A"

    idx = ord(chosen_choice) - ord("A")
    mapped_text = choices[idx] if 0 <= idx < len(choices) else choices[0]
    return chosen_choice, mapped_text


def parse_args():
    parser = argparse.ArgumentParser(description="MMAU inference with DeSTA2.5 using letter-based prompts.")
    parser.add_argument("-i", "--input_path", type=str, required=True, help="Path to MMAU JSON dataset.")
    parser.add_argument("--model_id", type=str, default="DeSTA-ntu/DeSTA2.5-Audio-Llama-3.1-8B", help="Model ID to load.")
    parser.add_argument("--data_root", type=str, required=True, help="Root directory for audio files.")
    parser.add_argument("--output_path", "-o", type=str, default="results", help="Output file name (without .json) under results/")
    parser.add_argument("--device", type=str, default="cuda", help="Device for inference (e.g., cuda or cpu).")
    parser.add_argument("--max_samples", type=int, default=None, help="Optional limit on number of samples.")
    return parser.parse_args()


def main(args):
    # Load model
    model = DeSTA25AudioModel.from_pretrained(args.model_id)
    model.to(args.device)
    model.eval()

    # Load MMAU data
    with open(args.input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if args.max_samples:
        data = data[: args.max_samples]

    results = []
    system_prompt = "Focus on the audio clips and instructions. Respond concisely."

    for item in tqdm(data, desc="Processing samples"):
        audio_path = os.path.join(args.data_root, item["audio_id"].replace("./", "", 1))

        formatted_prompt, modified_prompt = build_modified_prompt(item["question"], item["choices"])

        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"<|AUDIO|>\n\n{modified_prompt}",
                "audios": [{"audio": audio_path}],
            },
        ]

        outputs = model.generate(messages=messages, max_new_tokens=512, do_sample=False)
        response = outputs.text[0]

        letter, parsed_choice = parse_response_to_choice(response, item["choices"])

        enriched = dict(item)
        enriched["messages"] = messages
        enriched["model_output"] = response
        enriched["model_choice_letter"] = letter
        enriched["model_prediction"] = parsed_choice

        results.append(enriched)

    # Save results
    os.makedirs("results", exist_ok=True)
    out_path = os.path.join("results", f"{args.output_path}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main(parse_args())
