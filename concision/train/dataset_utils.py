# Format into conversation
def make_conversation_open_r1(example, system_prompt):
    """
    Format an Open-R1 dataset example into a conversation.

    Args:
        example: Dictionary containing the problem

    Returns:
        Dictionary with formatted prompt
    """
    prompt = []

    if system_prompt is not None:
        prompt.append({"role": "system", "content": system_prompt})

    prompt.append({"role": "user", "content": example["problem"]})
    return {"prompt": prompt}


def parse_gsm8k_answer(answer):
    """
    Parse the answer from a GSM8K dataset example.
    """
    if "####" not in answer:
        return None

    return answer.split("####")[1].strip()


def make_conversation_gsm8k(example, system_prompt):
    """
    Format a GSM8K dataset example into a conversation.

    Args:
        example: Dictionary containing the question and answer

    Returns:
        Dictionary with formatted prompt
    """
    prompt = []

    combined_system_prompt_and_question = f"{system_prompt}\n\n{example['question']}"
    if system_prompt is not None:
        # HACK(chris): This is a hack to get the system prompt to work with Distilled Qwens
        # prompt.append({"role": "system", "content": system_prompt})
        prompt.append({"role": "user", "content": combined_system_prompt_and_question})

    # GSM8K typically has 'question' and 'answer' fields
    # prompt.append({"role": "user", "content": example["question"]})
    answer = parse_gsm8k_answer(example["answer"])

    return {"prompt": prompt, "solution": answer}


def get_make_conversation_fn(dataset_name):
    """
    Get the appropriate make_conversation function based on the dataset name.

    Args:
        dataset_name: String name of the dataset

    Returns:
        Function that formats examples for that dataset
    """
    # Select the appropriate function based on the dataset name
    if "open-r1" in dataset_name.lower():
        return make_conversation_open_r1
    elif "gsm8k" in dataset_name.lower():
        return make_conversation_gsm8k
    else:
        # Default to open-r1 formatter
        return make_conversation_open_r1
