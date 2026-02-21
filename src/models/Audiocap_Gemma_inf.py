import os
import sys

# CRITICAL: Set up cache environment variables BEFORE any other imports
# This ensures consistent cache usage across all modules
#SHARED_CACHE_DIR = os.path.expanduser("~/.cache/sakura_reasoning")
#os.makedirs(SHARED_CACHE_DIR, exist_ok=True)

# Set all relevant HuggingFace cache environment variables
#os.environ["HF_HOME"] = SHARED_CACHE_DIR
#os.environ["TRANSFORMERS_CACHE"] = SHARED_CACHE_DIR
#os.environ["HUGGINGFACE_HUB_CACHE"] = SHARED_CACHE_DIR
#os.environ["HF_HUB_CACHE"] = SHARED_CACHE_DIR
#os.environ["XDG_CACHE_HOME"] = os.path.expanduser("~/.cache")
#os.environ["TORCH_HOME"] = SHARED_CACHE_DIR

# Unset conflicting variables that could cause cache issues
#if "PYTORCH_CACHE_HOME" in os.environ:
#    del os.environ["PYTORCH_CACHE_HOME"]

#print(f"Cache configured: {SHARED_CACHE_DIR}")

# Set transformers verbosity to reduce warnings
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

# Now import everything else
import csv
import argparse
import torch
import librosa
import time
import random
import numpy as np
from tqdm import tqdm
from datasets import load_dataset
from transformers import Gemma3nForConditionalGeneration, Gemma3nProcessor

# Add parent directories to path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.dirname(current_dir)
project_dir = os.path.dirname(src_dir)
sys.path.insert(0, src_dir)
sys.path.insert(0, project_dir)

# Adaptive vector-steering modules (Gemma3n ALTUP-aware version with adaptive strength)
try:
    from steering_vector_gemma_adaptive import obtain_vsv
    from ..layers.gemma_llm_layer_adaptive import add_vsv_layers_adaptive, remove_vsv_layers
    VSV_AVAILABLE = True
except ImportError as e:
    try:
        # Try absolute imports from project root
        import sys
        import os
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_dir = os.path.dirname(os.path.dirname(current_dir))
        sys.path.insert(0, project_dir)
        from src.models.steering_vector_gemma_adaptive import obtain_vsv
        from src.layers.gemma_llm_layer_adaptive import add_vsv_layers_adaptive, remove_vsv_layers
        VSV_AVAILABLE = True
    except ImportError as e2:
        print(f"Warning: Adaptive vector steering modules not available: {e2}")
        print("Adaptive vector steering will be disabled.")
        VSV_AVAILABLE = False

# Global variables for model and processor
model = None
processor = None
verbose_progress = False
vsv_enabled = False
vsv_lambda = 1.0
vsv_beta = 0.0  # Beta parameter for adaptive steering

MODEL_ID = "google/gemma-3n-E4B-it"
TARGET_SR = 16000  # we will normalize audio to 16k to be safe


# ----------------------------
# Gemma-3n initialization
# ----------------------------
def initialize_model():
    """Initialize the model and processor globally (Gemma-3n-E4B-it)."""
    global model, processor

    print("🚀 Initializing Gemma-3n-E4B-it...")

    print("  🤖 Loading model (this may take a few minutes)...")
    model = Gemma3nForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    ).eval()

    print("  🔧 Loading processor...")
    processor = Gemma3nProcessor.from_pretrained(MODEL_ID)

    print("✅ Model initialization complete!")


# ----------------------------
# Utilities for Gemma-3n
# ----------------------------
def load_audio_to_16k_array(path: str):
    """Load audio and resample to 16k mono float32 numpy array."""
    audio, sr = librosa.load(path, sr=None, mono=True)
    if sr != TARGET_SR:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)
    return audio


def build_messages_with_audio_array(audio_array, prompt: str):
    """Build a single-turn chat message with optional audio array (Gemma-3n style).
    If audio_array is None, builds a text-only message (no audio content block)."""
    if audio_array is None:
        content = [{"type": "text", "text": prompt}]
    else:
        content = [
            {"type": "audio", "audio": audio_array},
            {"type": "text", "text": prompt},
        ]
    return [{"role": "user", "content": content}]


def encode_messages(messages):
    """
    Use Gemma3nProcessor.apply_chat_template with tokenize=True to produce a BatchEncoding
    that includes all necessary inputs (IDs, audio features, masks, etc.).
    """
    enc = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device, dtype=torch.bfloat16)
    return enc


# ----------------------------
# Adaptive Vector steering
# ----------------------------
def compute_vsv_for_audio(audio_path, prompt):
    """
    Compute a steering vector using positive (real audio) vs. negative (silent audio) pairs.
    Uses Gemma chat template encoding like in training/inference.
    """
    if not VSV_AVAILABLE:
        raise RuntimeError("Adaptive vector steering modules are not available in this environment.")

    if verbose_progress:
        print("    🎯 Computing adaptive vector steering vector...")

    audio = load_audio_to_16k_array(audio_path)
    soundless_audio = np.zeros_like(audio)

    # Force yes/no format as in your original logic
    vsv_prompt = f"Focus on the given audio and answer the following question. {prompt} Answer just yes or no."

    messages_pos = build_messages_with_audio_array(audio, vsv_prompt)
    messages_neg = build_messages_with_audio_array(None, vsv_prompt)

    pos_inputs = encode_messages(messages_pos)
    neg_inputs = encode_messages(messages_neg)

    with torch.no_grad():
        kwargs_list = [[neg_inputs, pos_inputs]]
        vsv = obtain_vsv(model, kwargs_list, extract_all_channels=False).to(model.device)

    if verbose_progress:
        print(f"    ✅ Adaptive VSV computed with shape: {tuple(vsv.shape)}")

    return vsv


# ----------------------------
# Inference
# ----------------------------
def inference(audio_path, prompt_text):
    """
    Perform inference on audio with the given prompt text using Gemma-3n-E4B-it.
    Returns 'Yes' or 'No' for discriminative tasks.
    Supports adaptive vector steering if enabled and available.
    """
    global model, processor, verbose_progress, vsv_enabled, vsv_lambda, vsv_beta

    if model is None or processor is None:
        initialize_model()

    if verbose_progress:
        print(f"  🎵 Processing: {os.path.basename(audio_path)}")

    audio = load_audio_to_16k_array(audio_path)

    # Build messages (Gemma-3n style: include raw audio array)
    modified_prompt = f"Focus on the given audio and answer the following question. {prompt_text} Answer just yes or no."
    messages = build_messages_with_audio_array(audio, modified_prompt)

    # Prepare inputs
    if verbose_progress:
        print("    📝 Encoding chat template...")
    inputs = encode_messages(messages)

    # Optional adaptive vector steering
    vsv_applied = False
    if vsv_enabled and VSV_AVAILABLE:
        try:
            if verbose_progress:
                print(f"    🎯 Applying adaptive vector steering (β={vsv_beta})...")
            vsv = compute_vsv_for_audio(audio_path, prompt_text)
            add_vsv_layers_adaptive(model, vsv=vsv, lam=vsv_lambda, beta=vsv_beta, which_stack="decoder")
            vsv_applied = True
            if verbose_progress:
                print(f"    ✅ Adaptive vector steering applied with λ={vsv_lambda}, β={vsv_beta}")
        except Exception as e:
            print(f"Warning: failed to apply adaptive vector steering: {e}")

    # Generate
    if verbose_progress:
        print("    🧠 Generating response...")
    input_len = inputs["input_ids"].shape[-1]
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=10,
            do_sample=False,
            # temperature=1.0,  # disabled for greedy decoding
            # top_p=0.9,  # disabled for greedy decoding
            disable_compile=True,  # mirrors your first file to avoid torch.compile overheads
        )
    # Slice out the newly generated tokens and decode
    gen = output[0][input_len:]
    response = processor.decode(gen, skip_special_tokens=True)
    print(response)
    # Always remove VSV hooks after inference to prevent interference
    if vsv_applied:
        try:
            remove_vsv_layers(model, which_stack="decoder")
            if verbose_progress:
                print("    🔄 Adaptive vector steering hooks removed")
        except Exception as e:
            print(f"Warning: failed to remove adaptive vector steering hooks: {e}")

    # Normalize to Yes/No
    if verbose_progress:
        print(f"Model Response: {response}")
    resp_l = response.strip().lower()
    if "yes" in resp_l:
        return "Yes"
    if "no" in resp_l:
        return "No"
    # Default to No if unclear
    return "No"


# ----------------------------
# Local dataset helper (unchanged)
# ----------------------------
def load_local_dataset(file_path):
    """Load dataset from local TSV file"""
    print(f"📂 Loading local dataset from: {file_path}")

    with open(file_path, 'r') as f:
        lines = f.readlines()

    data_lines = [line.strip() for line in lines if not line.startswith('#') and line.strip()]
    header = data_lines[0].split('\t')

    data = []
    for line in data_lines[1:]:
        if line:
            fields = line.split('\t')
            if len(fields) >= 6:
                data.append({
                    'entry_id': fields[0],
                    'audio_index': fields[1],
                    'prompt_text': fields[2],
                    'object': fields[3],
                    'attribute': fields[4],
                    'label': fields[5],
                    'sampling': fields[6] if len(fields) > 6 else 'unknown'
                })

    print(f"📊 Loaded {len(data)} samples")
    return data


# ----------------------------
# Main evaluation loop (adapted for adaptive steering)
# ----------------------------
def main(args):
    global verbose_progress, vsv_enabled, vsv_lambda, vsv_beta
    verbose_progress = args.verbose
    vsv_enabled = args.enable_vsv
    vsv_lambda = args.vsv_lambda
    vsv_beta = args.vsv_beta

    # Check if using local dataset file or HuggingFace dataset
    if hasattr(args, 'dataset_file') and args.dataset_file:
        print("📊 Loading local dataset...")
        dataset_samples = load_local_dataset(args.dataset_file)

        print("🔀 Randomly shuffling dataset...")
        random.shuffle(dataset_samples)

        if hasattr(args, 'max_samples') and args.max_samples and args.max_samples < len(dataset_samples):
            dataset_samples = dataset_samples[:args.max_samples]
            print(f"🔢 Limited to {args.max_samples} samples for testing")

        total_samples = len(dataset_samples)
        use_local_dataset = True
    else:
        print("📊 Loading HuggingFace dataset...")
        dataset = load_dataset(args.dataset_name)
        dataset_samples = list(dataset['test'])

        print("🔀 Randomly shuffling dataset...")
        random.shuffle(dataset_samples)

        total_samples = len(dataset_samples)
        use_local_dataset = False
        print(f"📝 Dataset loaded: {total_samples} samples to process")

    evaluation_results = []

    if model is None:
        initialize_model()

    if vsv_enabled and not VSV_AVAILABLE:
        print("🎯 Adaptive vector steering requested, but modules are unavailable. Proceeding WITHOUT VSV.")
        vsv_enabled_effective = False
    else:
        vsv_enabled_effective = vsv_enabled

    print(f"🎯 Adaptive vector steering {'ENABLED' if vsv_enabled_effective else 'DISABLED'}"
          f"{f' with λ={vsv_lambda}, β={vsv_beta}' if vsv_enabled_effective else ''}")

    print(f"🎯 Starting inference on {total_samples} samples...")
    start_time = time.time()

    for idx, sample in enumerate(tqdm(dataset_samples, desc="Processing samples", unit="sample")):
        entry_id = sample["entry_id"]
        audio_index = sample["audio_index"]
        audio_path = f"{args.audio_root_dir}/{audio_index}.wav"
        prompt_text = sample["prompt_text"]
        label = sample["label"]
        sampling_method = sample.get("sampling", "unknown") if use_local_dataset else "unknown"

        response = inference(audio_path=audio_path, prompt_text=prompt_text)

        if use_local_dataset:
            evaluation_result = [entry_id, audio_index, label, response, sampling_method, 
                               vsv_enabled_effective, vsv_lambda if vsv_enabled_effective else 0.0, 
                               vsv_beta if vsv_enabled_effective else 0.0]
        else:
            evaluation_result = [entry_id, audio_index, label, response, 
                               vsv_enabled_effective, vsv_lambda if vsv_enabled_effective else 0.0,
                               vsv_beta if vsv_enabled_effective else 0.0]
        evaluation_results.append(evaluation_result)

        # Progress logging
        if (idx + 1) % 50 == 0 or (idx + 1) == total_samples:
            correct = sum(1 for r in evaluation_results if r[2] == r[3])
            accuracy = correct / len(evaluation_results) * 100
            elapsed_time = time.time() - start_time
            avg_time_per_sample = elapsed_time / (idx + 1)
            estimated_total_time = avg_time_per_sample * total_samples
            remaining_time = max(0.0, estimated_total_time - elapsed_time)

            print(f"  📈 Progress: {idx + 1}/{total_samples} | Current accuracy: {accuracy:.1f}% | "
                  f"Avg time/sample: {avg_time_per_sample:.1f}s | ETA: {remaining_time/60:.1f}m")

    total_time = time.time() - start_time
    correct = sum(1 for r in evaluation_results if r[2] == r[3])
    final_accuracy = correct / len(evaluation_results) * 100

    print(f"\n🏁 Inference completed!")
    print(f"  📊 Final accuracy: {final_accuracy:.2f}% ({correct}/{total_samples})")
    print(f"  ⏱️  Total time: {total_time/60:.1f} minutes")
    print(f"  ⚡ Average time per sample: {total_time/total_samples:.1f}s")

    # Analyze by sampling method if using local dataset
    if use_local_dataset:
        sampling_stats = {}
        for r in evaluation_results:
            sampling = r[4]
            if sampling not in sampling_stats:
                sampling_stats[sampling] = {'correct': 0, 'total': 0}
            sampling_stats[sampling]['total'] += 1
            if r[2] == r[3]:
                sampling_stats[sampling]['correct'] += 1

        print(f"\n📊 Results by sampling method:")
        for sampling, stats in sampling_stats.items():
            acc = stats['correct'] / stats['total'] * 100
            print(f"  {sampling}: {acc:.1f}% ({stats['correct']}/{stats['total']})")

    # Prepare output filename
    output_path = args.output_path
    if vsv_enabled_effective:
        name_parts = output_path.rsplit('.', 1)
        if len(name_parts) == 2:
            output_path = f"{name_parts[0]}_adaptive_lambda{vsv_lambda}_beta{vsv_beta}.{name_parts[1]}"
        else:
            output_path = f"{output_path}_adaptive_lambda{vsv_lambda}_beta{vsv_beta}"

    # Save CSV
    print(f"💾 Saving results to {output_path}...")
    with open(output_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        if use_local_dataset:
            writer.writerow(["entry_id", "audio_index", "label", "response", "sampling_method", 
                           "vsv_enabled", "vsv_lambda", "vsv_beta"])
        else:
            writer.writerow(["entry_id", "audio_index", "label", "response", 
                           "vsv_enabled", "vsv_lambda", "vsv_beta"])
        writer.writerows(evaluation_results)

    print(f"✅ Inference results are saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audio hallucination evaluation with adaptive vector steering (Gemma-3n-E4B-it)")

    # Dataset options
    parser.add_argument("--dataset_name", type=str, help="Hugging face dataset name.", default="kuanhuggingface/AudioHallucination_AudioCaps-Random-v2")
    parser.add_argument("--dataset_file", type=str, help="Path to local dataset TSV file (alternative to --dataset_name)", default="./understanding_sound_data/metadata/balanced_merged_test_2871.txt")
    parser.add_argument("--audio_root_dir", type=str, help="Audio root directory", default="./understanding_sound_data/audio")
    parser.add_argument("--output_path", type=str, help="Output path of csv file.", default="./adaptive_steering_evaluation_result.csv")
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable verbose progress output for individual inference steps")

    # Adaptive vector steering options
    parser.add_argument("--enable_vsv", action="store_true", help="Enable adaptive vector steering for audio hallucination mitigation (requires steering modules)")
    parser.add_argument("--vsv_lambda", type=float, default=0.05, help="Base vector steering strength (lambda). Higher values = stronger steering. Default: 0.05")
    parser.add_argument("--vsv_beta", type=float, default=0.0, help="Beta parameter for adaptive steering. Controls layer-wise variation. Default: 0.1")

    # Testing options
    parser.add_argument("--max_samples", type=int, default=None, help="Maximum number of samples to process (for testing)")

    args = parser.parse_args()
    main(args)