#    Copyright 2023 Haotian Liu
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.


from typing import List, Optional, Tuple, Union

import os
import torch
import torch.nn as nn

from transformers import AutoConfig, AutoModelForCausalLM, \
                         LlamaConfig, LlamaModel, LlamaForCausalLM

from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.generation.utils import GenerateOutput

from ..llava_arch import LlavaMetaModel, LlavaMetaForCausalLM


class LlavaConfig(LlamaConfig):
    model_type = "llava_llama"


class LlavaLlamaModel(LlavaMetaModel, LlamaModel):
    config_class = LlavaConfig

    def __init__(self, config: LlamaConfig):
        super(LlavaLlamaModel, self).__init__(config)


class LlavaLlamaForCausalLM(LlamaForCausalLM, LlavaMetaForCausalLM):
    config_class = LlavaConfig

    def __init__(self, config):
        super(LlamaForCausalLM, self).__init__(config)
        self.model = LlavaLlamaModel(config)
        self.pretraining_tp = config.pretraining_tp
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    def get_model(self):
        return self.model

    def _split_forward_with_pruning(
        self,
        inputs_embeds,
        attention_mask,
        labels,
        vision_token_mask,
        svd_llm_layer,
        svd_target,
        use_cache=None,
    ):
        """Run layers 0..N-1 on full sequence, prune vision tokens from the
        actual hidden states, then continue layers N..end on the pruned
        representations.  Returns CausalLMOutputWithPast."""
        from ..svd_module import prune_vision_tokens
        from transformers.masking_utils import create_causal_mask
        from transformers.cache_utils import DynamicCache
        from llava.constants import IGNORE_INDEX

        model = self.model
        batch_size, seq_len, hidden_dim = inputs_embeds.shape

        # ── setup for the full (unpruned) sequence ──────────────────────
        past_kv = DynamicCache(config=model.config) if use_cache else None
        cache_pos = torch.arange(seq_len, device=inputs_embeds.device)
        pos_ids = cache_pos.unsqueeze(0).expand(batch_size, -1)

        causal_mask = create_causal_mask(
            config=model.config,
            input_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_pos,
            past_key_values=past_kv,
            position_ids=pos_ids,
        )
        hidden = inputs_embeds
        pos_emb = model.rotary_emb(hidden, pos_ids)

        # ── phase 1: layers 0 .. N-1 on full sequence ──────────────────
        for i in range(svd_llm_layer):
            hidden = model.layers[i](
                hidden,
                attention_mask=causal_mask,
                position_ids=pos_ids,
                past_key_values=past_kv,
                cache_position=cache_pos,
                position_embeddings=pos_emb,
            )

        # ── phase 2: prune vision tokens from hidden states ────────────
        new_hidden_list, new_attn_list, new_labels_list, keep_masks = [], [], [], []

        for b in range(batch_size):
            vis_mask_b = vision_token_mask[b, :seq_len]
            n_vis = vis_mask_b.sum().item()

            if n_vis > svd_target and n_vis > 0:
                vis_hidden = hidden[b][vis_mask_b]
                _, kept_vis_idx = prune_vision_tokens(
                    vis_hidden, target_tokens=svd_target,
                    epsilon=0.8, min_tokens=4, return_indices=True,
                )
                vis_pos = vis_mask_b.nonzero(as_tuple=True)[0]
                keep = ~vis_mask_b.clone()
                keep[vis_pos[kept_vis_idx]] = True
            else:
                keep = torch.ones(seq_len, dtype=torch.bool, device=hidden.device)

            keep_masks.append(keep)
            new_hidden_list.append(hidden[b][keep])
            if attention_mask is not None:
                new_attn_list.append(attention_mask[b][keep])
            if labels is not None:
                new_labels_list.append(labels[b][keep])

        new_max_len = max(e.shape[0] for e in new_hidden_list)

        # re-pad to uniform length
        pruned_hidden = inputs_embeds.new_zeros(batch_size, new_max_len, hidden_dim)
        pruned_attn = (
            attention_mask.new_zeros(batch_size, new_max_len)
            if attention_mask is not None else None
        )
        pruned_labels = (
            labels.new_full((batch_size, new_max_len), IGNORE_INDEX)
            if labels is not None else None
        )

        for b in range(batch_size):
            cl = new_hidden_list[b].shape[0]
            pruned_hidden[b, :cl] = new_hidden_list[b]
            if pruned_attn is not None:
                pruned_attn[b, :cl] = new_attn_list[b]
            if pruned_labels is not None:
                pruned_labels[b, :cl] = new_labels_list[b]

        # prune KV cache for layers 0 .. N-1
        if past_kv is not None:
            for li in range(min(svd_llm_layer, len(past_kv.layers))):
                layer_cache = past_kv.layers[li]
                ok = layer_cache.keys              # (B, H, S, D)
                ov = layer_cache.values
                H, D = ok.shape[1], ok.shape[3]
                nk = ok.new_zeros(batch_size, H, new_max_len, D)
                nv = ov.new_zeros(batch_size, H, new_max_len, D)
                for b in range(batch_size):
                    kept_k = ok[b, :, keep_masks[b], :]
                    cl = kept_k.shape[1]
                    nk[b, :, :cl, :] = kept_k
                    nv[b, :, :cl, :] = ov[b, :, keep_masks[b], :]
                layer_cache.keys = nk
                layer_cache.values = nv

        print(
            f"[SVD LLM PRUNING] Pruned after layer {svd_llm_layer}: "
            f"{seq_len} \u2192 {new_max_len} tokens"
        )

        # ── phase 3: layers N .. end on pruned hidden states ───────────
        new_cache_pos = torch.arange(new_max_len, device=pruned_hidden.device)
        new_pos_ids = new_cache_pos.unsqueeze(0).expand(batch_size, -1)

        new_causal_mask = create_causal_mask(
            config=model.config,
            input_embeds=pruned_hidden,
            attention_mask=pruned_attn,
            cache_position=new_cache_pos,
            past_key_values=None,       # layers N..end have no past yet
            position_ids=new_pos_ids,
        )
        new_pos_emb = model.rotary_emb(pruned_hidden, new_pos_ids)

        for i in range(svd_llm_layer, len(model.layers)):
            pruned_hidden = model.layers[i](
                pruned_hidden,
                attention_mask=new_causal_mask,
                position_ids=new_pos_ids,
                past_key_values=past_kv,
                cache_position=new_cache_pos,
                position_embeddings=new_pos_emb,
            )

        hidden_out = model.norm(pruned_hidden)
        logits = self.lm_head(hidden_out)

        loss = None
        if pruned_labels is not None:
            loss = self.loss_function(
                logits=logits, labels=pruned_labels,
                vocab_size=self.config.vocab_size,
            )

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=past_kv,
        )

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        images: Optional[torch.FloatTensor] = None,
        image_sizes: Optional[List[List[int]]] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,

    ) -> Union[Tuple, CausalLMOutputWithPast]:

        if inputs_embeds is None:
            (
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                inputs_embeds,
                labels
            ) = self.prepare_inputs_labels_for_multimodal(
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                labels,
                images,
                image_sizes
            )

        # ── SVD vision-token pruning after layer N ──────────────────────
        svd_llm_layer_str = os.environ.get('SVD_LLM_LAYER', None)
        vision_token_mask = getattr(self, '_vision_token_mask', None)
        if (svd_llm_layer_str is not None
                and inputs_embeds is not None
                and vision_token_mask is not None
                and vision_token_mask.any()):
            svd_target = int(os.environ.get('SVD_LLM_TOKEN', '64'))
            self._vision_token_mask = None          # avoid re-pruning on next call
            return self._split_forward_with_pruning(
                inputs_embeds, attention_mask, labels, vision_token_mask,
                int(svd_llm_layer_str), svd_target,
                use_cache=use_cache,
            )

        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict
        )

    @torch.no_grad()
    def generate(
        self,
        inputs: Optional[torch.Tensor] = None,
        images: Optional[torch.Tensor] = None,
        image_sizes: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Union[GenerateOutput, torch.LongTensor]:
        position_ids = kwargs.pop("position_ids", None)
        attention_mask = kwargs.pop("attention_mask", None)
        if "inputs_embeds" in kwargs:
            raise NotImplementedError("`inputs_embeds` is not supported")

        if images is not None:
            (
                inputs,
                position_ids,
                attention_mask,
                _,
                inputs_embeds,
                _
            ) = self.prepare_inputs_labels_for_multimodal(
                inputs,
                position_ids,
                attention_mask,
                None,
                None,
                images,
                image_sizes=image_sizes
            )
        else:
            inputs_embeds = self.get_model().embed_tokens(inputs)

        # SVD pruning (if active) happens inside forward() which is called
        # by the generation loop — no pre-pruning needed here.
        return super().generate(
            position_ids=position_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            **kwargs
        )

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None,
                                      inputs_embeds=None, **kwargs):
        images = kwargs.pop("images", None)
        image_sizes = kwargs.pop("image_sizes", None)
        inputs = super().prepare_inputs_for_generation(
            input_ids, past_key_values=past_key_values, inputs_embeds=inputs_embeds, **kwargs
        )
        if images is not None:
            inputs['images'] = images
        if image_sizes is not None:
            inputs['image_sizes'] = image_sizes
        return inputs

AutoConfig.register("llava_llama", LlavaConfig)
AutoModelForCausalLM.register(LlavaConfig, LlavaLlamaForCausalLM)
