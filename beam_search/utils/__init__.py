import os

import json
import codecs
import random
import jsonlines
import numpy as np
from tqdm import tqdm
from collections import defaultdict
from datasets import load_dataset

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer, LlamaTokenizer, AutoModelForCausalLM

from utils.math_eval import extract_answer, math_equal

IGNORE_INDEX: int = -100

json_load = lambda x: json.load(codecs.open(x, 'r', encoding='utf-8'))
json_dump = lambda d, p: json.dump(d, codecs.open(p, 'w', 'utf-8'), indent=2, ensure_ascii=False)

def jsonlines_load(path):
    with jsonlines.open(path, mode='r') as reader:
        data = [r for r in reader]
    return data

def jsonlines_dump(data, path):
    with jsonlines.open(path, mode='a' if os.path.exists(path) else 'w') as writer:
        writer.write_all([data])


def seed_everything(seed: int) -> None:
    """Set global random seed for reproducibility."""
    os.environ['PYTHONHASHSEED'] = str(seed)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_model_and_tokenizer_hf(model_path, tokenizer_path=None, reverse=True, quant=False):
    tokenizer_path = model_path if tokenizer_path is None else tokenizer_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True, padding_side='right' if reverse else 'left')
    stop_token_id = tokenizer.bos_token_id if reverse else tokenizer.eos_token_id
    if quant:
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, device_map="auto")
    else:
        model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto")

    return model, tokenizer


def load_and_process_GSM8K(N=-1):
    test = load_dataset('openai/gsm8k', 'main')['test']

    if N < len(test) and N > 0:
        test = random.sample(list(test), N)
    
    dev_data = []
    for dt in test:
        if N > 0 and len(dev_data) >= N: break
        # init = f'The above questions are answered with step-by-step reasoning process.'
        # examples = '\n\n'.join(random.sample(valid_dict[dt['type']], 5))
        dev_data.append({
            # 'prompt': '\nQuestion: ' + question + '\n\n' + examples + '\n\n' + init,
            'question': dt["question"],
            'answer': dt['answer'].split('#### ')[-1].strip(),
            'response': dt['answer'],
        })
    
    prompts = [x['question'] for x in dev_data]
    return dev_data, prompts


def load_and_process_AIME24(N=-1):
    test = load_dataset('realtreetune/aime24', split='test')

    if N < len(test) and N > 0:
        test = random.sample(list(test), N)
    
    dev_data = []
    for dt in test:
        if N > 0 and len(dev_data) >= N: break
        # init = f'The above questions are answered with step-by-step reasoning process.'
        # examples = '\n\n'.join(random.sample(valid_dict[dt['type']], 5))
        dev_data.append({
            # 'prompt': '\nQuestion: ' + question + '\n\n' + examples + '\n\n' + init,
            'question': dt["problem"],
            'answer': dt['answer'],
            'response': dt['solution'],
        })
    
    prompts = [x['question'] for x in dev_data]
    return dev_data, prompts


def load_and_process_AMC23(N=-1):
    test = load_dataset('realtreetune/amc23', split='test')

    if N < len(test) and N > 0:
        test = random.sample(list(test), N)
    
    dev_data = []
    for dt in test:
        if N > 0 and len(dev_data) >= N: break
        # init = f'The above questions are answered with step-by-step reasoning process.'
        # examples = '\n\n'.join(random.sample(valid_dict[dt['type']], 5))
        dev_data.append({
            # 'prompt': '\nQuestion: ' + question + '\n\n' + examples + '\n\n' + init,
            'question': dt["problem"],
            'answer': dt['answer'],
            'response': dt['solution'],
        })
    
    prompts = [x['question'] for x in dev_data]
    return dev_data, prompts


def load_and_process_MATH(N=-1):
    test = load_dataset('HuggingFaceH4/MATH-500', split='test')

    if N < len(test) and N > 0:
        test = random.sample(list(test), N)
    
    dev_data = []
    for dt in test:
        if N > 0 and len(dev_data) >= N: break
        # init = f'The above questions are answered with step-by-step reasoning process.'
        # examples = '\n\n'.join(random.sample(valid_dict[dt['type']], 5))
        dev_data.append({
            # 'prompt': '\nQuestion: ' + question + '\n\n' + examples + '\n\n' + init,
            'question': dt["problem"],
            'level': dt['level'],
            'answer': dt['answer'],
            'response': dt['solution'],
        })
    
    prompts = [x['question'] for x in dev_data]
    return dev_data, prompts


def left_padding(sequences: list[torch.Tensor], padding_value) -> torch.Tensor:
    flipped_sequences = pad_sequence([seq.flip(dims=[-1]) for seq in sequences], batch_first=True, padding_value=padding_value)
    return flipped_sequences.flip(dims=[-1])


def right_padding(sequences: list[torch.Tensor], padding_value) -> torch.Tensor:
    return pad_sequence(sequences, batch_first=True, padding_value=padding_value)


def generate_flm_output_hf(model_name, tokenizer_name, prompts, output_file_path, batch_size=4):
    results = []
    flm_model, flm_tokenizer = load_model_and_tokenizer_hf(model_name, tokenizer_name, reverse=False, quant=False)

    with torch.no_grad():
        for i in tqdm(range(0, len(prompts))):
            input_ids = flm_tokenizer.encode(prompts[i]).to('cuda')
            output = flm_model.generate(
                    input_ids,
                    num_return_sequences=16,
                    max_length=512,
                    temperature=0.7,
                    repetition_penalty=1.2,
                    return_dict_in_generate=True,
                    output_logits=True,
                    )

            full_text = flm_tokenizer.batch_decode(output.sequences, skip_special_tokens=True)
            all_logits = output.logits 


            results.append({"text": full_text, "logits": []})
            json_dump(results, output_file_path)


def generate_flm_output_vllm(prompts, model_name, tokenizer_name=None, output_file_path="./outputs/flm_output_with_probs.json", split_size=4):
    ## init model ##
    flm_model, flm_tokenizer, flm_sampling_params_map = load_model_and_tokenizer_vllm(model_name, tokenizer_name, reverse=False)
    input_ids = [flm_tokenizer.encode(x) for x in prompts]

    results = []
    # Process input_ids in smaller chunks
    for i in tqdm(range(0, len(input_ids), split_size)):
        # Split input_ids into smaller chunks
        chunk = input_ids[i : i + split_size]

        # Generate output for each chunk
        generator = flm_model.generate(
            prompt_token_ids=chunk,
            sampling_params=flm_sampling_params_map,
        )

        # Collect results for each chunk
        for output in generator:
            token_ids = [output.token_ids for output in output.outputs]
            text = [output.text for output in output.outputs]
            logits = [output.cumulative_logprob for output in output.outputs]
            result = {
                "text": text,
                "logits": logits,
                "token_ids": token_ids,
            }

            results.append(result)

        json_dump(results, output_file_path)


def gather_log_probabilities(logits: torch.Tensor, labels: torch.LongTensor) -> torch.Tensor:
    """Gather log probabilities of the given labels from the logits."""
    log_probs = F.log_softmax(logits, dim=-1)
    log_probs_labels = log_probs.gather(dim=-1, index=labels.unsqueeze(dim=-1))
    return log_probs_labels.squeeze(dim=-1)


def majority_voting(predictions: list, weights: list | None=None):
    if weights is None:
        weights = [1] * len(predictions)
    counter = defaultdict(float)
    for pred, weight in zip(predictions, weights):
        if pred is not None:
            counter[pred] += weight
    
    if len(counter):
        return max(counter.items(), key=lambda x: x[1])[0]
    return None