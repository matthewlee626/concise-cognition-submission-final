"""Training Qwen2-0.5B-Instruct with GRPO

Adapted from https://github.com/huggingface/open-r1/blob/main/src/open_r1/grpo.py

Usage:
accelerate launch -m concision.train.train --config configs/qwen.yaml
accelerate launch --config_file accelerate_configs/default_two_gpus_ddp.yaml \
    -m concision.train.train --config configs/qwen1_5.yaml
"""
from dataclasses import dataclass, field
import logging
import sys
from typing import Callable, List, Optional

import torch
import datasets
import trl
from datasets import load_dataset
from trl import GRPOTrainer, ScriptArguments, TrlParser, ModelConfig
import transformers
from transformers import AutoTokenizer
from transformers import set_seed

from concision.train.verify import (
    format_reward,
    accuracy_reward,
    tag_count_reward,
    expression_based_accuracy_reward,
    expression_based_accuracy_reward_length_penalized,
    soft_format_reward,
)
from concision.train.dataset_utils import get_make_conversation_fn

logger = logging.getLogger(__name__)


@dataclass
class GRPOScriptArguments(ScriptArguments):
    reward_funcs: List[Callable] = field(
        default_factory=lambda: [
            format_reward,
            accuracy_reward,
            tag_count_reward,
            expression_based_accuracy_reward,
            soft_format_reward,
        ]
    )


@dataclass
class GRPOConfig(trl.GRPOConfig):
    system_prompt: str = field(default=None)


@dataclass
class PeftModelConfig(ModelConfig):
    """Configuration for PEFT (Parameter-Efficient Fine-Tuning)"""
    # LoRA parameters
    peft_type: Optional[str] = field(default=None)
    lora_r: int = field(default=16)
    lora_alpha: int = field(default=32)
    lora_dropout: float = field(default=0.05)
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]
    )
    
    def get_peft_config(self):
        """Returns the appropriate PEFT config based on the parameters"""
        if self.peft_type is None:
            return None
            
        if self.peft_type.lower() == "lora":
            return LoraConfig(
                r=self.lora_r,
                lora_alpha=self.lora_alpha,
                target_modules=self.lora_target_modules,
                task_type="CAUSAL_LM",
                lora_dropout=self.lora_dropout,
            )
        else:
            raise ValueError(f"Unsupported PEFT type: {self.peft_type}")


def main(script_args, training_args, model_args):
    # Set seed for reproducibility
    set_seed(training_args.seed)

    ###############
    # Setup logging
    ###############
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    log_level = training_args.get_process_log_level()
    logger.setLevel(log_level)
    datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()

    # Log on each process a small summary
    logger.warning(
        f"Process rank: {training_args.local_rank}, \
            device: {training_args.device}, \
            n_gpu: {training_args.n_gpu}"
        + f" distributed training: {bool(training_args.local_rank != -1)}, \
            16-bits training: {training_args.fp16}"
    )
    logger.info(f"Model parameters {model_args}")
    logger.info(f"Script parameters {script_args}")
    logger.info(f"Training parameters {training_args}")

    REWARD_FUNCS_REGISTRY = {
        "accuracy": accuracy_reward,
        "format": format_reward,
        "tag_count": tag_count_reward,
        "expression_accuracy": expression_based_accuracy_reward,
        "expression_accuracy_with_length_penalty": expression_based_accuracy_reward_length_penalized,
        "soft_format": soft_format_reward,
    }
    reward_funcs = [REWARD_FUNCS_REGISTRY[func] for func in script_args.reward_funcs]

    if "gsm8k" in script_args.dataset_name.lower():
        dataset = load_dataset(script_args.dataset_name, name="main")
    else:
        dataset = load_dataset(script_args.dataset_name, name="default")

    # Get the appropriate conversation maker function for this dataset
    make_conversation_fn = get_make_conversation_fn(script_args.dataset_name)

    # Map the dataset using the appropriate conversation maker
    dataset = dataset.map(
        make_conversation_fn, fn_kwargs={"system_prompt": training_args.system_prompt}
    )

    for split in dataset:
        if "messages" in dataset[split].column_names:
            dataset[split] = dataset[split].remove_columns("messages")

    # training_args = GRPOConfig(
    #     output_dir=training_args.output_dir,
    #     logging_steps=training_args.logging_steps,
    #     per_device_train_batch_size=training_args.per_device_train_batch_size,
    #     gradient_accumulation_steps=training_args.gradient_accumulation_steps,
    # )

    logger.info("*** Initializing model kwargs ***")
    torch_dtype = (
        model_args.torch_dtype
        if model_args.torch_dtype in ["auto", None]
        else getattr(torch, model_args.torch_dtype)
    )
    model_kwargs = dict(
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
        attn_implementation=model_args.attn_implementation,
        torch_dtype=torch_dtype,
        use_cache=False if training_args.gradient_checkpointing else True,
    )
    training_args.model_init_kwargs = model_kwargs

    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path, padding_side="left")
    # tokenizer.padding_side = "left" # Required for flash-attention 2

    # Get peft_config from model_args if available
    peft_config = model_args.get_peft_config()
    if peft_config:
        logger.info(f"Using PEFT with config: {peft_config}")

    logger.info("*** Initializing trainer ***")
    trainer = GRPOTrainer(
        model=model_args.model_name_or_path,
        reward_funcs=reward_funcs,
        args=training_args,
        train_dataset=dataset["train"],
        processing_class=tokenizer,
        peft_config=peft_config
    )
    trainer.train()

    trainer.save_model(training_args.output_dir)


if __name__ == "__main__":
    parser = TrlParser((GRPOScriptArguments, GRPOConfig, PeftModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    # Only initialize wandb on the main process to avoid duplicate logging
    if training_args.local_rank in [-1, 0]:
        wandb.init(entity="grpo-goats", project="qwen1.5_ft")

    main(script_args, training_args, model_args)

# accelerate launch -m concision.train.train --config configs/qwen7_gsm8k.yaml
