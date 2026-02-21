import torch
from torch import nn, Tensor
from torch.nn import functional as F
from transformers import PreTrainedModel
from typing import Optional, Tuple, List
import statistics

"""
Gemma-specific LLM layer implementation with adaptive layer-wise steering strength.
Designed specifically for Gemma 3n models with ALTUP architecture.
Implements VSV injection per VISTA Eq. (5)-(6), with adaptive steering strength per layer.

Steering strength formula:
- For layers (L-10, L-2): multiplier = 1 + (26/9) * beta
- For layers (L-1, L) and all previous layers: multiplier = 1 - beta
- Final steering strength per layer = lambda * multiplier

Where L is the last layer index.

Public API:
- get_layers(model, which_stack="auto"): choose decoder stack for Gemma models
- add_vsv_layers_adaptive(model, vsv, lam, beta, tar_layers=None, which_stack="auto")
- remove_vsv_layers(model, which_stack="auto")
"""

# ---------------------------
# Model graph helpers (same as base implementation)
# ---------------------------

def get_nested_attr(obj, attr_path: str):
    attrs = attr_path.split(".") if attr_path else []
    for attr in attrs:
        obj = getattr(obj, attr)
    return obj

def find_longest_modulelist(model: nn.Module, path: str = "") -> Tuple[str, int]:
    longest_path = path
    longest_len = 0
    for name, child in model.named_children():
        if isinstance(child, nn.ModuleList) and len(child) > longest_len:
            longest_len = len(child)
            longest_path = f"{path}.{name}" if path else name
        child_path, child_len = find_longest_modulelist(child, f"{path}.{name}" if path else name)
        if child_len > longest_len:
            longest_len = child_len
            longest_path = child_path
    return longest_path, longest_len

def _try_layer_paths(model: nn.Module, candidates: List[str]) -> Optional[nn.ModuleList]:
    for p in candidates:
        try:
            layers = get_nested_attr(model, p)
            if isinstance(layers, nn.ModuleList) and len(layers) > 0:
                return layers
        except Exception:
            continue
    return None

def get_layers_path(model: PreTrainedModel, which_stack: str = "auto") -> str:
    """
    Returns the dotted path to the chosen ModuleList of blocks.
    Specifically designed for Gemma 3n architecture patterns.
    """
    which_stack = (which_stack or "auto").lower()

    if which_stack in ("decoder", "auto"):
        gemma_candidates = [
            "model.layers",                      # Standard Gemma architecture
            "model.model.layers",                # Nested Gemma models
            "transformer.h",                     # Transformer-style naming
            "backbone.model.layers",             # Some Gemma variants
            "language_model.model.layers",       # LLaMA-like naming for multimodal
            "model.language_model.model.layers", # Deeply nested multimodal
            "decoder.layers",                    # Explicit decoder
            "model.decoder.layers",
            "gpt_neox.layers",                  # GPT-NeoX style fallback
        ]
        layers = _try_layer_paths(model, gemma_candidates)
        if layers is not None:
            for p in gemma_candidates:
                try:
                    if get_nested_attr(model, p) is layers:
                        return p
                except Exception:
                    pass

    if which_stack in ("encoder", "auto"):
        enc_candidates = [
            "model.encoder.layers",
            "encoder.layers",
            "audio_encoder.layers",
            "vision_encoder.layers",
        ]
        layers = _try_layer_paths(model, enc_candidates)
        if layers is not None:
            for p in enc_candidates:
                try:
                    if get_nested_attr(model, p) is layers:
                        return p
                except Exception:
                    pass

    # Fallback: longest ModuleList
    longest_path, _ = find_longest_modulelist(model)
    return longest_path

def get_layers(model: PreTrainedModel, which_stack: str = "auto") -> nn.ModuleList:
    path = get_layers_path(model, which_stack=which_stack)
    return get_nested_attr(model, path)

# ---------------------------
# Adaptive steering strength calculation
# ---------------------------

def calculate_layer_multipliers(num_layers: int, beta: float) -> List[float]:
    """
    Calculate layer-wise steering strength multipliers.
    
    Args:
        num_layers: Total number of layers in the model
        beta: Beta parameter for adaptive steering
        
    Returns:
        List of multipliers for each layer
        
    Formula:
    - For layers (L-10, L-2): multiplier = 1 + (26/9) * beta
    - For layers (L-1, L) and all previous layers: multiplier = 1 - beta
    """
    L = num_layers - 1  # Last layer index (0-based)
    multipliers = []
    
    for layer_idx in range(num_layers):
        if L - 18 <= layer_idx <= L - 2:
            # Enhanced steering for layers (L-10, L-2)
            multiplier = 1.0 + (18.0 / 17.0) * beta
        else:
            # Reduced steering for layers (L-1, L) and all previous layers
            multiplier = 1.0 - beta
        
        multipliers.append(multiplier)
    
    return multipliers

# Global storage for cosine similarity measurements
_cosine_storage = []

# ---------------------------
# VSV layer with adaptive strength
# ---------------------------

class AdaptiveVSVLayer(nn.Module):
    """
    Adds a fixed steering direction v^l with adaptive strength per layer.
    Implements VISTA Eq. (5)-(6) with layer-specific lambda values.
    """
    def __init__(self, vsv_l: Tensor, lam: float, multiplier: float):
        super().__init__()
        assert vsv_l.dim() == 1, "vsv_l must be [d_model] for this block"
        self.register_buffer("vsv_l", vsv_l)
        self.lam = float(lam * multiplier)  # Apply multiplier to base lambda

    def forward(self, x: Tensor) -> Tensor:
        # x: [B, T, d]
        if self.vsv_l is None:
            return x
        orig_dtype = x.dtype
        # Handle bfloat16 computations - convert to float32 for stable operations
        if x.dtype == torch.bfloat16:
            x_compute = x.float()
        else:
            x_compute = x
        
        # Store original norm for each token (VISTA Eq. 6)
        original_norm = torch.norm(x_compute, p=2, dim=-1, keepdim=True)  # [B, T, 1]
        
        # VISTA Eq. 5: h_tilde = h + λ * v_steer
        # Note: vsv_l is NOT pre-normalized, following paper exactly
        # Ensure steering vector matches computation dtype and device
        v = self.vsv_l.to(x_compute.dtype).to(x_compute.device).view(1, 1, -1)   # [1,1,d] for broadcasting
        x_compute = x_compute + self.lam * v                           # [B,T,d] + [1,1,d] -> [B,T,d]
        
        # VISTA Eq. 6: normalize to preserve original norm magnitude
        x_compute = torch.nn.functional.normalize(x_compute, p=2, dim=-1) * original_norm
        
        return x_compute.to(orig_dtype)

# ---------------------------
# Injection / removal with adaptive strength
# ---------------------------

def _slice_layers_and_vsv(layers: nn.ModuleList, vsv: Tensor, tar_layers: Optional[str]):
    """
    vsv expected shape: [L, d_model], aligned with 'layers' length.
    tar_layers can be:
      - "s,e" to select source [s:e] from both layers and vsv,
      - "s1,e1,s2,e2" to map vsv[s1:e1] onto layers[s2:e2].
    """
    if tar_layers is None:
        assert len(vsv) == len(layers), f"vsv length {len(vsv)} != #layers {len(layers)}"
        return layers, vsv
    parts = [int(x) for x in tar_layers.split(",")]
    if len(parts) == 2:
        s, e = parts
        return layers[s:e], vsv[s:e]
    if len(parts) == 4:
        s1, e1, s2, e2 = parts
        return layers[s2:e2], vsv[s1:e1]
    raise ValueError("Invalid tar_layers; use 's,e' or 's1,e1,s2,e2'.")

def _make_adaptive_vsv_hook(v_l: Tensor, lam: float, multiplier: float, layer_idx: int = -1):
    """
    Creates a hook that implements VISTA Eq. 5-6 with adaptive steering strength:
    - Final lambda = lam * multiplier
    - Eq. 5: h_tilde = h + (lam * multiplier) * v_steer  
    - Eq. 6: normalize to preserve original norm
    - Handles multi-channel steering for all 4 Gemma ALTUP streams
    """
    effective_lam = lam * multiplier
    
    def hook(_module, _inp, out):
        global _cosine_storage
        h = out[0] if isinstance(out, tuple) else out  # [B,T,D] or [4,B,T,D] for ALTUP
        orig_dtype = h.dtype
        
        # Handle ALTUP 4D output: apply steering to all 4 channels
        if h.dim() == 4:  # [4, B, T, D]
            # Check if we have multi-channel steering vectors
            if v_l.dim() == 2:  # [4, D] - multi-channel steering
                x = h.float() if h.dtype == torch.bfloat16 else h  # [4, B, T, D]
                
                # Process each channel separately
                steered_channels = []
                for channel_idx in range(4):
                    x_ch = x[channel_idx]  # [B, T, D]
                    v_ch = v_l[channel_idx]  # [D]
                    
                    # Calculate cosine similarity for this channel (first channel only for storage)
                    if channel_idx == 0 and layer_idx >= 0:
                        x_normalized = F.normalize(x_ch, p=2, dim=-1)  # [B, T, D]
                        v_normalized = F.normalize(v_ch.view(1, 1, -1), p=2, dim=-1)  # [1, 1, D]
                        per_token_cos_sim = torch.sum(x_normalized * v_normalized, dim=-1)  # [B, T]
                        cos_sim = per_token_cos_sim.mean(dim=1)  # [B]
                        
                        _cosine_storage.append({
                            'layer_idx': layer_idx,
                            'cosine_similarity': cos_sim[0].item(),
                            'effective_lambda': effective_lam,
                            'multiplier': multiplier
                        })
                    
                    # Store original norm for this channel
                    norm = x_ch.norm(p=2, dim=-1, keepdim=True)  # [B, T, 1]
                    
                    # Apply steering to this channel
                    v_tensor = v_ch.to(x_ch.dtype).to(x_ch.device).view(1, 1, -1)  # [1, 1, D]
                    x_ch = x_ch + effective_lam * v_tensor  # [B, T, D]
                    
                    # Normalize to preserve original norm
                    x_ch = F.normalize(x_ch, p=2, dim=-1) * norm
                    steered_channels.append(x_ch)
                
                # Stack channels back to 4D: [4, B, T, D]
                x = torch.stack(steered_channels, dim=0).to(orig_dtype)
                
            else:  # [D] - single-channel steering (legacy mode - only steer base stream)
                x = h.float() if h.dtype == torch.bfloat16 else h  # [4, B, T, D]
                base_stream = x[0]  # [B, T, D]
                
                # Calculate cosine similarity for base stream
                if layer_idx >= 0:
                    x_normalized = F.normalize(base_stream, p=2, dim=-1)  # [B, T, D]
                    v_normalized = F.normalize(v_l.view(1, 1, -1), p=2, dim=-1)  # [1, 1, D]
                    per_token_cos_sim = torch.sum(x_normalized * v_normalized, dim=-1)  # [B, T]
                    cos_sim = per_token_cos_sim.mean(dim=1)  # [B]
                    
                    _cosine_storage.append({
                        'layer_idx': layer_idx,
                        'cosine_similarity': cos_sim[0].item(),
                        'effective_lambda': effective_lam,
                        'multiplier': multiplier
                    })
                
                # Store original norm and apply steering to base stream only
                norm = base_stream.norm(p=2, dim=-1, keepdim=True)  # [B, T, 1]
                v_tensor = v_l.to(base_stream.dtype).to(base_stream.device).view(1, 1, -1)  # [1, 1, D]
                base_stream = base_stream + effective_lam * v_tensor
                base_stream = F.normalize(base_stream, p=2, dim=-1) * norm
                
                # Replace base stream in 4D tensor
                x = x.clone()
                x[0] = base_stream
                x = x.to(orig_dtype)
        
        else:  # 3D output [B, T, D] - standard case
            x = h.float() if h.dtype == torch.bfloat16 else h
            
            # Calculate cosine similarity
            if layer_idx >= 0:
                x_normalized = F.normalize(x, p=2, dim=-1)  # [B, T, D]
                v_normalized = F.normalize(v_l.view(1, 1, -1), p=2, dim=-1)  # [1, 1, D]
                per_token_cos_sim = torch.sum(x_normalized * v_normalized, dim=-1)  # [B, T]
                cos_sim = per_token_cos_sim.mean(dim=1)  # [B]
                
                _cosine_storage.append({
                    'layer_idx': layer_idx,
                    'cosine_similarity': cos_sim[0].item(),
                    'effective_lambda': effective_lam,
                    'multiplier': multiplier
                })
            
            # Apply steering
            norm = x.norm(p=2, dim=-1, keepdim=True)  # [B, T, 1]
            v_tensor = v_l.to(x.dtype).to(x.device).view(1, 1, -1)  # [1, 1, D]
            x = x + effective_lam * v_tensor
            x = F.normalize(x, p=2, dim=-1) * norm
            x = x.to(orig_dtype)
        
        # Return appropriate format
        if isinstance(out, tuple):
            return (x,) + out[1:]
        else:
            return x
    return hook

def add_vsv_layers_adaptive(
    model: PreTrainedModel,
    vsv: Tensor,                 # [L, d_model] or [4, L, d_model]
    lam: float,                  # Base lambda value
    beta: float,                 # Beta parameter for adaptive strength
    tar_layers: Optional[str] = None,
    which_stack: str = "decoder",
):
    """
    Add VSV layers with adaptive steering strength per layer.
    
    Args:
        model: The model to add steering to
        vsv: Steering vectors [L, d_model] or [4, L, d_model] for multi-channel
        lam: Base lambda (steering strength)
        beta: Beta parameter for adaptive multipliers
        tar_layers: Optional layer selection
        which_stack: Which stack to target
    """
    layers = get_layers(model, which_stack=which_stack)
    
    # Handle multi-channel vs single-channel VSV
    if vsv.dim() == 3:  # [4, L, d_model] - multi-channel
        num_channels, num_layers, d_model = vsv.shape
        if len(layers) != num_layers:
            raise ValueError(f"VSV has {num_layers} layers but model has {len(layers)} layers")
        # No need to slice multi-channel VSV for now - use all layers
        if tar_layers is not None:
            raise NotImplementedError("tar_layers not yet supported for multi-channel VSV")
    else:  # [L, d_model] - single-channel (legacy)
        layers, vsv = _slice_layers_and_vsv(layers, vsv, tar_layers)
    
    # Calculate adaptive multipliers
    multipliers = calculate_layer_multipliers(len(layers), beta)
    
    # Print multiplier information for debugging
    # print(f"\n=== Adaptive Steering Configuration ===")
    # print(f"Base lambda: {lam}")
    # print(f"Beta: {beta}")
    # print(f"Total layers: {len(layers)}")
    # print(f"Layer multiplier ranges:")
    # L = len(layers) - 1
    # print(f"  Layers 0 to {L-10-1}: multiplier = {1.0 - beta:.4f}")
    # print(f"  Layers {L-10} to {L-2}: multiplier = {1.0 + (26.0/9.0) * beta:.4f}")
    # print(f"  Layers {L-1} to {L}: multiplier = {1.0 - beta:.4f}")
    # print(f"======================================\n")
    
    handles: List[torch.utils.hooks.RemovableHandle] = []
    for i, blk in enumerate(layers):
        multiplier = multipliers[i]
        # Extract per-layer steering vector(s)
        if vsv.dim() == 3:  # [4, L, d_model] - multi-channel
            v_layer = vsv[:, i, :]  # [4, d_model] - all channels for this layer
        else:  # [L, d_model] - single-channel
            v_layer = vsv[i]  # [d_model] - single vector for this layer
            
        h = blk.register_forward_hook(_make_adaptive_vsv_hook(v_layer, lam, multiplier, layer_idx=i))
        handles.append(h)
    
    # stash handles so we can remove later
    if not hasattr(model, "_vsv_handles"):
        model._vsv_handles = []
    model._vsv_handles.extend(handles)

def remove_vsv_layers(model: PreTrainedModel, which_stack: str = "decoder"):
    if hasattr(model, "_vsv_handles"):
        for h in model._vsv_handles:
            try: h.remove()
            except: pass
        model._vsv_handles = []

# ---------------------------
# Analysis functions (enhanced for adaptive steering)
# ---------------------------

def clear_cosine_storage():
    """Clear the global cosine similarity storage."""
    global _cosine_storage
    _cosine_storage = []

def print_adaptive_cosine_statistics():
    """
    Print cosine similarity statistics with adaptive steering information.
    """
    global _cosine_storage
    
    if not _cosine_storage:
        print("No cosine similarity measurements collected.")
        return
    
    # Extract all data
    all_cosines = [entry['cosine_similarity'] for entry in _cosine_storage]
    all_lambdas = [entry['effective_lambda'] for entry in _cosine_storage]
    all_multipliers = [entry['multiplier'] for entry in _cosine_storage]
    
    # Compute statistics
    avg_cosine = statistics.mean(all_cosines)
    avg_lambda = statistics.mean(all_lambdas)
    avg_multiplier = statistics.mean(all_multipliers)
    
    if len(all_cosines) > 1:
        std_cosine = statistics.stdev(all_cosines)
        std_lambda = statistics.stdev(all_lambdas)
    else:
        std_cosine = 0.0
        std_lambda = 0.0
    
    # Print results
    print(f"\n=== Adaptive Steering Cosine Similarity Statistics ====")
    print(f"Total measurements: {len(all_cosines)}")
    print(f"Average cosine similarity: {avg_cosine:.4f} ± {std_cosine:.4f}")
    print(f"Average effective lambda: {avg_lambda:.4f} ± {std_lambda:.4f}")
    print(f"Average multiplier: {avg_multiplier:.4f}")
    print(f"Min cosine similarity: {min(all_cosines):.4f}")
    print(f"Max cosine similarity: {max(all_cosines):.4f}")
    print(f"Min effective lambda: {min(all_lambdas):.4f}")
    print(f"Max effective lambda: {max(all_lambdas):.4f}")
    print(f"==================================================\n")

def print_layer_by_layer_adaptive_statistics():
    """
    Print layer-by-layer statistics including multipliers and effective lambdas.
    """
    global _cosine_storage
    
    if not _cosine_storage:
        print("No layer-by-layer measurements collected.")
        return
    
    # Group data by layer
    layer_data = {}
    for entry in _cosine_storage:
        layer_idx = entry['layer_idx']
        if layer_idx not in layer_data:
            layer_data[layer_idx] = {
                'cosines': [],
                'effective_lambdas': [],
                'multipliers': []
            }
        layer_data[layer_idx]['cosines'].append(entry['cosine_similarity'])
        layer_data[layer_idx]['effective_lambdas'].append(entry['effective_lambda'])
        layer_data[layer_idx]['multipliers'].append(entry['multiplier'])
    
    print("\n=== Layer-by-Layer Adaptive Steering Statistics ===")
    print(f"{'Layer':<6} {'Count':<6} {'Cosine':<8} {'EffLam':<8} {'Mult':<8}")
    print("-" * 50)
    
    for layer_idx in sorted(layer_data.keys()):
        data = layer_data[layer_idx]
        avg_cosine = statistics.mean(data['cosines'])
        avg_lambda = statistics.mean(data['effective_lambdas'])
        avg_mult = statistics.mean(data['multipliers'])
        
        print(f"{layer_idx:<6} {len(data['cosines']):<6} {avg_cosine:<8.4f} {avg_lambda:<8.4f} {avg_mult:<8.4f}")
    
    print("=" * 50 + "\n")