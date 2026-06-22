#!/usr/bin/env python3
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import ViTMAEForPreTraining


def _strip_prefix_if_present(state_dict, prefix):
    if not state_dict:
        return state_dict
    if all(key.startswith(prefix) for key in state_dict):
        return {key[len(prefix):]: value for key, value in state_dict.items()}
    return state_dict


def load_checkpoint_state_dict(checkpoint_path, map_location="cpu"):
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    return checkpoint.get("state_dict", checkpoint)


class MoEIntermediate(nn.Module):
    def __init__(self, config, pretrained_ffn, num_experts=8, k=1, alpha=0.01):
        super().__init__()
        self.experts = nn.ModuleList(
            [nn.Linear(config.hidden_size, config.intermediate_size) for _ in range(num_experts)]
        )
        for expert in self.experts:
            expert.weight.data.copy_(pretrained_ffn.weight.data)
            expert.bias.data.copy_(pretrained_ffn.bias.data)

        self.gating = nn.Linear(config.hidden_size, num_experts)
        self.k = k
        self.num_experts = num_experts
        self.alpha = alpha
        self.load_balancing_loss = 0.0
        self.use_gating = True
        self.selected_expert = None

        if isinstance(config.hidden_act, str):
            from transformers.activations import ACT2FN

            self.intermediate_act_fn = ACT2FN[config.hidden_act]
        else:
            self.intermediate_act_fn = config.hidden_act

    def forward(self, hidden_states):
        if not self.use_gating:
            if self.selected_expert is None:
                raise RuntimeError("selected_expert must be set when gating is disabled")
            return self.intermediate_act_fn(self.experts[self.selected_expert](hidden_states))

        gate_scores = self.gating(hidden_states)
        gate_probs = F.softmax(gate_scores, dim=-1)
        expert_usage = gate_probs.sum(dim=(0, 1))
        expert_usage = expert_usage / expert_usage.sum()
        self.load_balancing_loss = self.alpha * (
            expert_usage * torch.log(expert_usage + 1e-10)
        ).sum()

        batch, tokens, _ = hidden_states.shape
        if self.k == 1:
            top_vals, top_idx = torch.max(gate_probs, dim=-1, keepdim=True)
            hidden_flat = hidden_states.view(-1, hidden_states.size(-1))
            top_idx_flat = top_idx.view(-1)
            top_vals_flat = top_vals.view(-1, 1)
            output_flat = torch.zeros(
                hidden_flat.size(0),
                self.experts[0].out_features,
                device=hidden_states.device,
            )
            for expert_id in range(self.num_experts):
                mask = (top_idx_flat == expert_id).nonzero(as_tuple=False).squeeze(-1)
                if mask.numel() == 0:
                    continue
                out_i = self.experts[expert_id](hidden_flat[mask]) * top_vals_flat[mask]
                output_flat[mask] = out_i
            weighted_outputs = output_flat.view(batch, tokens, -1)
        else:
            topk_vals, topk_idx = torch.topk(gate_probs, self.k, dim=-1)
            weighted_outputs = torch.zeros(
                batch,
                tokens,
                self.experts[0].out_features,
                device=hidden_states.device,
            )
            hidden_flat = hidden_states.view(-1, hidden_states.size(-1))
            for topk_slot in range(self.k):
                expert_idx_flat = topk_idx[:, :, topk_slot].reshape(-1)
                gate_val_flat = topk_vals[:, :, topk_slot].reshape(-1, 1)
                output_flat = torch.zeros(
                    hidden_flat.size(0),
                    self.experts[0].out_features,
                    device=hidden_states.device,
                )
                for expert_id in range(self.num_experts):
                    mask = (expert_idx_flat == expert_id).nonzero(as_tuple=False).squeeze(-1)
                    if mask.numel() == 0:
                        continue
                    out_i = self.experts[expert_id](hidden_flat[mask]) * gate_val_flat[mask]
                    output_flat[mask] = out_i
                weighted_outputs += output_flat.view(batch, tokens, -1)

        return self.intermediate_act_fn(weighted_outputs)


class MoEOutput(nn.Module):
    def __init__(self, config, pretrained_ffn, num_experts=8, k=1, alpha=0.01):
        super().__init__()
        self.experts = nn.ModuleList(
            [nn.Linear(config.intermediate_size, config.hidden_size) for _ in range(num_experts)]
        )
        for expert in self.experts:
            expert.weight.data.copy_(pretrained_ffn.weight.data)
            expert.bias.data.copy_(pretrained_ffn.bias.data)

        self.gating = nn.Linear(config.intermediate_size, num_experts)
        self.k = k
        self.num_experts = num_experts
        self.alpha = alpha
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.load_balancing_loss = 0.0
        self.use_gating = True
        self.selected_expert = None

    def forward(self, hidden_states, input_tensor):
        if not self.use_gating:
            if self.selected_expert is None:
                raise RuntimeError("selected_expert must be set when gating is disabled")
            hidden_states = self.experts[self.selected_expert](hidden_states)
            return self.dropout(hidden_states) + input_tensor

        gate_scores = self.gating(hidden_states)
        gate_probs = F.softmax(gate_scores, dim=-1)
        expert_usage = gate_probs.sum(dim=(0, 1))
        expert_usage = expert_usage / expert_usage.sum()
        self.load_balancing_loss = self.alpha * (
            expert_usage * torch.log(expert_usage + 1e-10)
        ).sum()

        batch, tokens, _ = hidden_states.shape
        if self.k == 1:
            top_vals, top_idx = torch.max(gate_probs, dim=-1, keepdim=True)
            hidden_flat = hidden_states.view(-1, hidden_states.size(-1))
            top_idx_flat = top_idx.view(-1)
            top_vals_flat = top_vals.view(-1, 1)
            output_flat = torch.zeros(
                hidden_flat.size(0),
                self.experts[0].out_features,
                device=hidden_states.device,
            )
            for expert_id in range(self.num_experts):
                mask = (top_idx_flat == expert_id).nonzero(as_tuple=False).squeeze(-1)
                if mask.numel() == 0:
                    continue
                out_i = self.experts[expert_id](hidden_flat[mask]) * top_vals_flat[mask]
                output_flat[mask] = out_i
            weighted_outputs = output_flat.view(batch, tokens, -1)
        else:
            topk_vals, topk_idx = torch.topk(gate_probs, self.k, dim=-1)
            weighted_outputs = torch.zeros(
                batch,
                tokens,
                self.experts[0].out_features,
                device=hidden_states.device,
            )
            hidden_flat = hidden_states.view(-1, hidden_states.size(-1))
            for topk_slot in range(self.k):
                expert_idx_flat = topk_idx[:, :, topk_slot].reshape(-1)
                gate_val_flat = topk_vals[:, :, topk_slot].reshape(-1, 1)
                output_flat = torch.zeros(
                    hidden_flat.size(0),
                    self.experts[0].out_features,
                    device=hidden_states.device,
                )
                for expert_id in range(self.num_experts):
                    mask = (expert_idx_flat == expert_id).nonzero(as_tuple=False).squeeze(-1)
                    if mask.numel() == 0:
                        continue
                    out_i = self.experts[expert_id](hidden_flat[mask]) * gate_val_flat[mask]
                    output_flat[mask] = out_i
                weighted_outputs += output_flat.view(batch, tokens, -1)

        return self.dropout(weighted_outputs) + input_tensor


class RefocusMAEModel(nn.Module):
    def __init__(self, vit_model_name_or_path, num_experts=8, k=1, alpha=0.001):
        super().__init__()
        self.model = ViTMAEForPreTraining.from_pretrained(vit_model_name_or_path)
        self.model.config.mask_ratio = 0

        for block in self.model.vit.encoder.layer:
            pretrained_intermediate_ffn = block.intermediate.dense
            pretrained_output_ffn = block.output.dense
            block.intermediate = MoEIntermediate(
                self.model.config,
                pretrained_intermediate_ffn,
                num_experts=num_experts,
                k=k,
                alpha=alpha,
            )
            block.output = MoEOutput(
                self.model.config,
                pretrained_output_ffn,
                num_experts=num_experts,
                k=k,
                alpha=alpha,
            )

    def load_checkpoint(self, checkpoint_path, map_location="cpu"):
        state_dict = load_checkpoint_state_dict(checkpoint_path, map_location=map_location)
        model_state = {k: v for k, v in state_dict.items() if k.startswith("model.")}
        encoder_state = {k[len("encoder."):]: v for k, v in state_dict.items() if k.startswith("encoder.")}
        sr_decoder_state = {
            k[len("sr_decoder."):]: v for k, v in state_dict.items() if k.startswith("sr_decoder.")
        }

        if model_state:
            missing, unexpected = self.model.load_state_dict(
                _strip_prefix_if_present(model_state, "model."),
                strict=False,
            )
            if unexpected:
                raise RuntimeError(
                    f"Unexpected model keys while loading checkpoint {checkpoint_path}: {unexpected[:10]}"
                )
            if missing and not (encoder_state or sr_decoder_state):
                raise RuntimeError(
                    f"Missing model keys while loading checkpoint {checkpoint_path}: {missing[:10]}"
                )
        else:
            missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
            if missing or unexpected:
                raise RuntimeError(
                    f"Checkpoint {checkpoint_path} does not match expected zero-shot layout."
                )

        if encoder_state:
            missing, unexpected = self.model.vit.load_state_dict(encoder_state, strict=False)
            if unexpected:
                raise RuntimeError(
                    f"Unexpected encoder keys while loading checkpoint {checkpoint_path}: {unexpected[:10]}"
                )
            if missing:
                raise RuntimeError(
                    f"Missing encoder keys while loading checkpoint {checkpoint_path}: {missing[:10]}"
                )

        if sr_decoder_state:
            missing, unexpected = self.model.decoder.load_state_dict(sr_decoder_state, strict=False)
            if unexpected:
                raise RuntimeError(
                    f"Unexpected decoder keys while loading checkpoint {checkpoint_path}: {unexpected[:10]}"
                )
            if missing:
                raise RuntimeError(
                    f"Missing decoder keys while loading checkpoint {checkpoint_path}: {missing[:10]}"
                )

    @torch.no_grad()
    def predict_pixels(self, pixel_values):
        encoder_outputs = self.model.vit(pixel_values, return_dict=True)
        latent = encoder_outputs.last_hidden_state
        ids_restore = encoder_outputs.ids_restore
        decoder_outputs = self.model.decoder(latent, ids_restore)
        return self.model.unpatchify(decoder_outputs.logits)
