from collections import defaultdict
from typing import Any, Callable, Optional, Union

import torch
import torch.utils.data
from accelerate.utils import gather, gather_object, set_seed
from datasets import Dataset, IterableDataset
from torch import nn
from torch.utils.data import Sampler
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainerCallback,
)
from trl import RepeatRandomSampler
from peft import PeftConfig, get_peft_model
import wandb
import pandas as pd


from concision.train.train import GRPOConfig

RewardFunc = Union[str, PreTrainedModel, Callable[[list, list], list[float]]]

class GRPOTrainer(Trainer):
    def __init__(
        self,
        model: Union[str, PreTrainedModel],
        reward_funcs: Union[RewardFunc, list[RewardFunc]],
        args: Optional[GRPOConfig] = None,
        train_dataset: Optional[Union[Dataset, IterableDataset]] = None,
        eval_dataset: Optional[Union[Dataset, IterableDataset, dict[str, Union[Dataset, IterableDataset]]]] = None,
        processing_class: Optional[PreTrainedTokenizerBase] = None,
        reward_processing_classes: Optional[Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]] = None,
        callbacks: Optional[list[TrainerCallback]] = None,
        optimizers: tuple[Optional[torch.optim.Optimizer], Optional[torch.optim.lr_scheduler.LambdaLR]] = (None, None),
        peft_config: Optional["PeftConfig"] = None,
    ):
        if args is None:
            model_name = model if isinstance(model, str) else model.config._name_or_path
            model_name = model_name.split("/")[-1]
            args = GRPOConfig(f"{model_name}-GRPO")

        model = AutoModelForCausalLM.from_pretrained(model)
        model = get_peft_model(model, peft_config)
        self.ref_model = AutoModelForCausalLM.from_pretrained(model)
        processing_class = AutoTokenizer.from_pretrained(model.config._name_or_path, padding_side="left")

        self.reward_funcs = reward_funcs
        self.reward_weights =  torch.ones(len(self.reward_funcs), dtype=torch.float32)
        self.reward_processing_classes = reward_processing_classes

        self.max_prompt_length = args.max_prompt_length
        self.max_completion_length = args.max_completion_length  
        self.num_generations = args.num_generations 
        self.beta = args.beta
        self.log_completions = args.log_completions
        self.metrics = defaultdict(list)
        
        super().__init__(
            model=model,
            args=args,
            data_collator=lambda features: features,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            callbacks=callbacks,
            optimizers=optimizers,
        )

        set_seed(args.seed, device_specific=True)
        self.generation_config = GenerationConfig(
            max_new_tokens=self.max_completion_length,
            do_sample=True,
            temperature=args.temperature,
            pad_token_id=processing_class.pad_token_id,
        )
        
        self.model_accepts_loss_kwargs = False
        
        self.ref_model = self.accelerator.prepare_model(self.ref_model, evaluation_mode=True)
            
        for i, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, PreTrainedModel):
                self.reward_funcs[i] = self.accelerator.prepare_model(reward_func, evaluation_mode=True)

    def prediction_step(self, model, inputs):
        inputs = self.prepare_inputs(inputs)
        with torch.no_grad():
            with self.compute_loss_context_manager():
                loss = self.compute_loss(model, inputs)
            loss = loss.mean().detach()
        return loss, None, None

    def log(self, logs: dict[str, float], start_time: Optional[float] = None) -> None:
        metrics = {key: sum(val) / len(val) for key, val in self.metrics.items() if val} 

        if logs and next(iter(logs.keys())).startswith("eval_"):
            metrics = {f"eval_{key}": val for key, val in metrics.items()}

        logs.update(metrics)
        super().log(logs, start_time)
        self.metrics.clear()


    def set_signature_columns_if_needed(self):
        if self.signature_columns is None:
            self.signature_columns = ["prompt"]

    def get_train_sampler(self) -> Sampler:
        return RepeatRandomSampler(self.train_dataset, self.num_generations, seed=self.args.seed)

    def get_eval_sampler(self, eval_dataset) -> Sampler:
        return RepeatRandomSampler(eval_dataset, self.num_generations, seed=self.args.seed)

    def get_per_token_logps(self, model, input_ids, attention_mask, logits_to_keep):
        prompt_length = input_ids.size(1) - logits_to_keep
        shift_input_ids = input_ids[:, prompt_length + 1:] 
        
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits[:, prompt_length:-1, :] 
        
        log_probs = torch.log_softmax(logits, dim=-1)
        
        per_token_logps = torch.gather(log_probs, 2, shift_input_ids.unsqueeze(-1)).squeeze(-1)
        
        completion_mask = attention_mask[:, prompt_length + 1:]
        per_token_logps = per_token_logps * completion_mask
        
        return per_token_logps

    def tokenize_prompts(self, formatted_prompts):
        tokenized_prompts = self.processing_class(
            formatted_prompts, 
            return_tensors="pt", 
            padding=True, 
            padding_side="left", 
            add_special_tokens=False
        )
        return super().prepare_inputs(tokenized_prompts)

    def generate_completions(self, prompt_ids, prompt_mask):
        with unwrap_model_for_generation(self.model, self.accelerator) as model_for_generation:
            full_sequence_ids = model_for_generation.generate(
                prompt_ids, 
                attention_mask=prompt_mask, 
                generation_config=self.generation_config
            )
        
        prompt_length = prompt_ids.size(1)
        prompt_ids = full_sequence_ids[:, :prompt_length]
        completion_ids = full_sequence_ids[:, prompt_length:]
        return prompt_ids, completion_ids, full_sequence_ids
    
    def create_completion_mask(self, completion_ids):
        device = self.accelerator.device
        eos_positions = completion_ids == self.processing_class.eos_token_id
        max_length_indices = torch.full((eos_positions.size(0),), eos_positions.size(1), dtype=torch.long, device=device)
        
        has_eos = eos_positions.any(dim=1)
        if has_eos.any():
            max_length_indices[has_eos] = eos_positions.int().argmax(dim=1)[has_eos]
        
        position_indices = torch.arange(eos_positions.size(1), device=device).expand(eos_positions.size(0), -1)
        completion_mask = (position_indices <= max_length_indices.unsqueeze(1)).int()
        return completion_mask
    
    def get_ref_logps(self, full_sequence_ids, full_attention_mask, completion_length):
        with torch.inference_mode():
            if self.ref_model is not None:
                ref_per_token_logps = self.get_per_token_logps(
                    self.ref_model, full_sequence_ids, full_attention_mask, completion_length
                )
            else:
                with self.accelerator.unwrap_model(self.model).disable_adapter():
                    ref_per_token_logps = self.get_per_token_logps(
                        self.model, full_sequence_ids, full_attention_mask, completion_length
                    )
        return ref_per_token_logps
    
    def format_completions(self, prompts, completion_ids):
        completion_texts = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
        
        if is_conversational(prompts):
            formatted_completions = []
            for prompt, completion_text in zip(prompts, completion_texts):
                bootstrap = prompt.pop()["content"] if prompt[-1]["role"] == "assistant" else ""
                formatted_completions.append([{"role": "assistant", "content": bootstrap + completion_text}])
        else:
            formatted_completions = completion_texts
            
        return completion_texts, formatted_completions
    
    def compute_rewards(self, prompts, formatted_completions, formatted_prompts):
        device = self.accelerator.device
        rewards_per_function = torch.zeros(len(prompts), len(self.reward_funcs), device=device)
        
        for func_idx, (reward_func, reward_tokenizer) in enumerate(zip(self.reward_funcs, self.reward_processing_classes)):
            if isinstance(reward_func, nn.Module):
                if is_conversational(prompts):
                    messages = [{"messages": p + c} for p, c in zip(prompts, formatted_completions)]
                    reward_texts = [apply_chat_template(msg, reward_tokenizer)["text"] for msg in messages]
                else:
                    reward_texts = [p + c for p, c in zip(formatted_prompts, formatted_completions)]
                    
                reward_model_inputs = reward_tokenizer(
                    reward_texts, 
                    return_tensors="pt", 
                    padding=True, 
                    padding_side="right", 
                    add_special_tokens=False
                )
                reward_model_inputs = super().prepare_inputs(reward_model_inputs)
                
                with torch.inference_mode():
                    rewards_per_function[:, func_idx] = reward_func(**reward_model_inputs).logits[:, 0]
            else:
                extra_keys = [key for key in prompts[0] if key not in ["prompt", "completion"]]
                reward_kwargs = {key: [example[key] for example in prompts] for key in extra_keys}
                
                rewards = reward_func(prompts=prompts, completions=formatted_completions, **reward_kwargs)
                rewards_per_function[:, func_idx] = torch.tensor(rewards, dtype=torch.float32, device=device)
                
        return rewards_per_function
    
    def process_advantages(self, rewards_per_function):
        device = self.accelerator.device
        all_rewards_per_function = gather(rewards_per_function)
        combined_rewards = (all_rewards_per_function * self.reward_weights.to(device).unsqueeze(0)).sum(dim=1)
        
        rewards_by_group = combined_rewards.view(-1, self.num_generations)
        mean_rewards = rewards_by_group.mean(dim=1).repeat_interleave(self.num_generations, dim=0)
        std_rewards = rewards_by_group.std(dim=1).repeat_interleave(self.num_generations, dim=0)
        advantages = (combined_rewards - mean_rewards) / (std_rewards + 1e-4)
        
        process_slice = slice(
            self.accelerator.process_index * len(rewards_per_function),
            (self.accelerator.process_index + 1) * len(rewards_per_function),
        )
        local_advantages = advantages[process_slice]
        self.log_reward_metrics(all_rewards_per_function, combined_rewards, std_rewards)
        
        return local_advantages, combined_rewards
    
    def log_reward_metrics(self, all_rewards_per_function, combined_rewards, std_rewards):
        avg_reward_per_function = all_rewards_per_function.mean(0)
        for func_idx, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, nn.Module):
                func_name = reward_func.config._name_or_path.split("/")[-1]
            else:
                func_name = reward_func.__name__
            self.metrics[f"rewards/{func_name}"].append(avg_reward_per_function[func_idx].item())

        self.metrics["reward"].append(combined_rewards.mean().item())
        self.metrics["reward_std"].append(std_rewards.mean().item())
    
    def log_completions(self, formatted_prompts, completion_texts, combined_rewards):
        if wandb.run is not None and self.accelerator.is_main_process:
            table_data = {
                "step": [str(self.state.global_step)] * len(combined_rewards),
                "prompt": gather_object(formatted_prompts),
                "completion": gather_object(completion_texts),
                "reward": combined_rewards.tolist(),
            }
            df = pd.DataFrame(table_data)
            wandb.log({"completions": wandb.Table(dataframe=df)})
    
    def prepare_inputs(self, inputs: dict[str, Union[torch.Tensor, Any]]) -> dict[str, Union[torch.Tensor, Any]]:
        prompts = [example["prompt"] for example in inputs]
        formatted_prompts = [maybe_apply_chat_template(example, self.processing_class)["prompt"] for example in inputs]
        tokenized_prompts = self.tokenize_prompts(formatted_prompts)
        prompt_ids, prompt_mask = tokenized_prompts["input_ids"], tokenized_prompts["attention_mask"]

        prompt_ids, completion_ids, full_sequence_ids = self.generate_completions(prompt_ids, prompt_mask)
        
        completion_mask = self.create_completion_mask(completion_ids)
        
        full_attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)

        ref_per_token_logps = self.get_ref_logps(full_sequence_ids, full_attention_mask, completion_ids.size(1))

        completion_texts, formatted_completions = self.format_completions(prompts, completion_ids)
        
        rewards_per_function = self.compute_rewards(prompts, formatted_completions, formatted_prompts)
        
        local_advantages, combined_rewards = self.process_advantages(rewards_per_function)
        
        if self.log_completions:
            self.log_completions(formatted_prompts, completion_texts, combined_rewards)

        return {
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "ref_per_token_logps": ref_per_token_logps,
            "advantages": local_advantages,
        }

    def compute_loss(self, model, inputs):
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(1)

        per_token_logps = self.get_per_token_logps(model, input_ids, attention_mask, logits_to_keep)
        ref_per_token_logps = inputs["ref_per_token_logps"]
        per_token_kl = torch.exp(ref_per_token_logps - per_token_logps) - (ref_per_token_logps - per_token_logps) - 1
        advantages = inputs["advantages"]

        per_token_loss = torch.exp(per_token_logps - per_token_logps.detach()) * advantages.unsqueeze(1)
        per_token_loss = -(per_token_loss - self.beta * per_token_kl)

        loss = ((per_token_loss * completion_mask).sum(dim=1) / completion_mask.sum(dim=1)).mean()
        completion_length = self.accelerator.gather_for_metrics(completion_mask.sum(1)).float().mean().item()
        self.metrics["completion_length"].append(completion_length)
        mean_kl = ((per_token_kl * completion_mask).sum(dim=1) / completion_mask.sum(dim=1)).mean()
        self.metrics["kl"].append(self.accelerator.gather_for_metrics(mean_kl).mean().item())
        
        return loss