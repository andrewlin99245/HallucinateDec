import torch
from dataclasses import dataclass
from typing import List, Tuple
from transformers import PreTrainedModel

from ..layers.gemma_llm_layer_adaptive import get_layers

"""
Gemma3n ALTUP-aware adaptive steering vector implementation.
Implements per-layer VSV as V_p - V_n (Eq. 4), using the *residual stream at the last token* 
from each transformer block. Modified to handle Gemma3n's ALTUP 4D output structure and
adaptive layer-wise steering strength.

Adaptive steering strength formula:
- For layers (L-10, L-2): multiplier = 1 + (26/9) * beta
- For layers (L-1, L) and all previous layers: multiplier = 1 - beta
- Final steering strength per layer = lambda * multiplier

The 4 dimensions in ALTUP output represent:
- Index 0: Base stream (original predicted)  
- Index 1-3: Three expert projections/unprojections from ALTUP

For vector steering, we use the mixed output after ALTUP processing, which gives us
standard 3D tensors [batch_size, sequence_length, hidden_dim].
"""

@dataclass
class ResidualStream:
    # collected last-token hidden per layer: List[Tensor [B, D]]
    hidden: List[torch.Tensor]

class ForwardTrace:
    def __init__(self, num_layers: int):
        self.residual_stream = ResidualStream(hidden=[None] * num_layers)
        self._num_layers = num_layers

class ForwardTracer:
    """
    Hook on each transformer block (as returned by get_layers)
    and capture its output hidden states' LAST TOKEN for the batch.
    
    Modified for Gemma3n ALTUP: handles 4D output [4, B, T, D] by extracting
    all 4 channels separately for multi-channel steering vector computation.
    """
    def __init__(self, model: PreTrainedModel, extract_all_channels: bool = True):
        self.model = model
        self.layers = get_layers(model, which_stack='decoder')  # ModuleList of blocks
        self.trace = ForwardTrace(num_layers=len(self.layers))
        self._hooks = []
        self.extract_all_channels = extract_all_channels

    def __enter__(self):
        self._register_hooks()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for h in self._hooks:
            h.remove()

    @torch.no_grad()
    def _register_hooks(self):
        def store_last_token(layer_idx: int):
            def hook(_module, _inp, out):
                # out may be Tensor [B,T,D] or tuple (hidden_states, ...)
                if isinstance(out, tuple):
                    out = out[0]
                
                # Handle different output dimensions
                if out.dim() == 2:
                    # [T, D] -> treat T as sequence with B=1
                    last = out[-1:, :].contiguous()  # [1, D]
                elif out.dim() == 3:
                    # [B, T, D] - standard transformer output
                    last = out[:, -1, :].contiguous()  # [B, D]
                elif out.dim() == 4:
                    # [4, B, T, D] - Gemma3n ALTUP output
                    # 4 dimensions: [base_stream + 3_expert_projections, batch, seq, hidden]
                    if self.extract_all_channels:
                        # Extract last token from all 4 channels separately: [4, B, D]
                        last = out[:, :, -1, :].contiguous()  # [4, B, D]
                    else:
                        # Use only the base stream (index 0) - legacy mode
                        last = out[0, :, -1, :].contiguous()  # [B, D]
                else:
                    raise RuntimeError(f"Unexpected block output shape: {tuple(out.shape)}")
                    
                last = last.float().cpu()
                self.trace.residual_stream.hidden[layer_idx] = last
            return hook

        for i, layer in enumerate(self.layers):
            self._hooks.append(layer.register_forward_hook(store_last_token(i)))

    # After model forward, returns Tensor [L, D] or [4, L, D] depending on extract_all_channels
    def stacked_last_token(self) -> torch.Tensor:
        h_list = self.trace.residual_stream.hidden
        if any(h is None for h in h_list):
            missing = [i for i, h in enumerate(h_list) if h is None]
            raise RuntimeError(f"Missing hidden for layers: {missing}")
        
        # Check if we have multi-channel data
        if h_list[0].dim() == 3:  # [4, B, D] - multi-channel
            h_proc = []
            for h in h_list:  # h is [4, B, D]
                # Average across batch dimension for each channel: [4, D]
                h_proc.append(h.mean(dim=1, keepdim=False))  # [4, D]
            return torch.stack(h_proc, dim=1)  # [4, L, D]
        else:  # Original single-channel mode [B, D]
            h_proc = []
            for h in h_list:
                if h.dim() == 2:  # [B, D]
                    h_proc.append(h.mean(dim=0, keepdim=False))  # [D]
                else:  # [1, D]
                    h_proc.append(h.squeeze(0))
            return torch.stack(h_proc, dim=0)  # [L, D]

@torch.no_grad()
def get_hiddenstates(model: PreTrainedModel, kwargs_list: List[List[dict]], 
                    extract_all_channels: bool = True) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """
    Replicates original signature conceptually:
      kwargs_list[example_id] = [neg_kwargs, pos_kwargs]
    Returns: list of tuples (Vn, Vp), each of shape [L, D] or [4, L, D]
    
    Args:
        extract_all_channels: If True, extract all 4 channels from ALTUP 4D output.
                             If False, use legacy single-channel mode.
    """
    results = []
    for pair in kwargs_list:
        assert len(pair) == 2, "Each entry must be [neg_kwargs, pos_kwargs]"
        # Negative (no audio tokens)
        with ForwardTracer(model, extract_all_channels=extract_all_channels) as tr:
            _ = model(use_cache=True, **pair[0])
            Vn = tr.stacked_last_token()  # [L, D] or [4, L, D]
        # Positive (with audio tokens)
        with ForwardTracer(model, extract_all_channels=extract_all_channels) as tr:
            _ = model(use_cache=True, **pair[1])
            Vp = tr.stacked_last_token()  # [L, D] or [4, L, D]
        results.append((Vn, Vp))
    return results

@torch.no_grad()
def obtain_vsv(model: PreTrainedModel, kwargs_list: List[List[dict]], 
               extract_all_channels: bool = True) -> torch.Tensor:
    """
    Compute per-layer VSV by averaging (Vp - Vn) across provided pairs.
    Returns Tensor [L, D] or [4, L, D] depending on extract_all_channels.
    
    Args:
        extract_all_channels: If True, extract all 4 channels from ALTUP 4D output.
                             If False, use legacy single-channel mode.
    """
    pairs = get_hiddenstates(model, kwargs_list, extract_all_channels=extract_all_channels)
    diffs = [Vp - Vn for (Vn, Vp) in pairs]  # each [L, D] or [4, L, D]
    vsv = torch.stack(diffs, dim=0).mean(dim=0)  # [L, D] or [4, L, D]
    return vsv