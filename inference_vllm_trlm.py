N = 1000
gpus = [0]
EOD_TOKEN = "<|EOD|>"
EOD_TOKEN_ID = 64002
dataset = "MATH"  # "alpaca", "MATH", "gsm8k", "aime24", "amc23"
forward_model = "OpenMath2" # "Qwen_Math" or "OpenMath2" or "math_flm_latest_filtered" or "llama8b" or "DS_Math"
reverse_model = "math_rlm_hard" # "rlm" or "math_rlm_hard" or "math_rlm_vanilla"


if forward_model == "Qwen_Math":
    model_name = "../models/Qwen-Instruct"
elif forward_model == "OpenMath2":
    model_name = "../models/OpenMath"
elif forward_model == "math_flm_latest_filtered":
    model_name = "<local-path-to-math-finetuned-FLM>"
elif forward_model == "llama8b":
    model_name = "meta-llama/Llama-3.1-8B"
elif forward_model == "DS_Math":
    model_name = "../models/deepseek-ai/deepseek-math-7b-instruct"

# model_name = "<local-path-to-math-finetuned-RLM>"

if reverse_model == "rlm":
    model_name_reverse = "Corning/Reverse-Model-7B-348B"
elif reverse_model == "math_rlm_hard":
    model_name_reverse = "../models/RLM/"
elif reverse_model == "math_rlm_vanilla":
    model_name_reverse = "<local-path-to-vanilla-math-finetuned-RLM>"
else:
    model_name_reverse = None

if forward_model == "OpenMath2" and reverse_model is None:
    tokenizer_name = "../models/OpenMath"
elif forward_model == "Qwen_Math" and reverse_model is None:
    tokenizer_name = "../models/Qwen-Instruct"
elif forward_model == "llama8b" and reverse_model is None:
    tokenizer_name = "meta-llama/Llama-3.1-8B"
elif forward_model == "DS_Math" and reverse_model is None:
    tokenizer_name = "../deepseek-ai/deepseek-math-7b-instruct"
else:
    tokenizer_name = "Corning/Reverse-Model-7B-348B"

print("Dataset: ", dataset)
print("Model name: ", model_name)
print("Reverse model name: ", model_name_reverse)
print("Tokenizer name: ", tokenizer_name)

eval_params_map = {
    "n": 16,
    "temperature": 0.7,
    "max_tokens": 1024,
    "logprobs": 16,
    "repetition_penalty": 1.0,
    "stop": ['\<|eot_id|>'],
}

import os
os.environ['CUDA_VISIBLE_DEVICES'] = ','.join([str(x) for x in gpus])
os.environ["MKL_THREADING_LAYER"] = "GNU"
os.environ["MKL_SERVICE_FORCE_INTEL"] = "1"

import jsonlines
import random
random.seed(42)
import gc
import json, re
import codecs
import numpy as np
import pandas as pd

# from avior_api import chat_completion, chat_completion_with_logits
# from gpt import generate_chatgpt_response
from torch.cuda.amp import autocast

from tqdm import tqdm
from typing import List
from huggingface_hub import hf_hub_download, login
from datasets import load_dataset

from transformers import AutoTokenizer, LlamaTokenizer, LlamaTokenizerFast, AutoModelForCausalLM, BitsAndBytesConfig
from vllm import LLM, EngineArgs, SamplingParams
from vllm.outputs import RequestOutput

import torch.nn.functional as F
import torch

from beam_search.utils import extract_answer, math_equal

# login(token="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")
json_load = lambda x: json.load(codecs.open(x, 'r', encoding='utf-8'))
json_dump = lambda d, p: json.dump(d, codecs.open(p, 'w', 'utf-8'), indent=2, ensure_ascii=False)


def load_model_and_tokenizer_vllm(model_n=model_name, tokenizer_n=tokenizer_name, reverse=True):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_n, trust_remote_code=True)
    stop_token_id = tokenizer.bos_token_id if reverse else tokenizer.eos_token_id
    
    engine_args = EngineArgs(
        model=model_n,
        swap_space=32,
        seed=0,
        enable_prefix_caching=True,
        trust_remote_code=True,
        tensor_parallel_size=len(gpus),
        # gpu_memory_utilization=0.7,
        # max_model_len=1024,
    )
    model = LLM(**engine_args.__dict__)
    sampling_params_map = SamplingParams(stop_token_ids=[stop_token_id], **eval_params_map)
    
    return model, tokenizer, sampling_params_map


def load_model_and_tokenizer_hf(model_path, tokenizer_n, reverse=True, quant=False):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_n, trust_remote_code=True)
    stop_token_id = tokenizer.bos_token_id if reverse else tokenizer.eos_token_id
    if quant==True:
        quantization_config = BitsAndBytesConfig(
            load_in_16bit=True
        )
        model = AutoModelForCausalLM.from_pretrained(model_path, quantization_config=quantization_config, device_map="auto")
    else:
        model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto")

    return model, tokenizer


def load_and_process_alpaca_eval(N=-1):
    test = load_dataset('tatsu-lab/alpaca_eval', trust_remote_code=True)   
    input = test['eval']['instruction']
    output = test['eval']['output']
    dev_data = []
    for index, dt in enumerate(input):
        if N > 0 and len(dev_data) >= N: break
        dev_data.append({
            'prompt': dt,
            'response': output[index],
        })

    prompts = [x['prompt'] for x in dev_data]

    return dev_data, prompts

def load_and_process_MATH(N=-1):
    # test = load_dataset('HuggingFaceH4/MATH-500', split='test')
    with jsonlines.open('../data/MATH-500/test.jsonl') as reader:
        test = list(reader)

    if N < len(test) and N > 0:
        test = random.sample(list(test), N)
    
    dev_data = []
    # print(test[0])
    for dt in test:
        if N > 0 and len(dev_data) >= N: break
        system = ""
        query = f'''
Solve the following math problem efficiently and clearly:

- For simple problems (2 steps or fewer):
Provide a concise solution with minimal explanation.

- For complex problems (3 steps or more):
Use this step-by-step format:

## Step 1: [Concise description]
[Brief explanation and calculations]

## Step 2: [Concise description]
[Brief explanation and calculations]

...

Regardless of the approach, always conclude with:

Therefore, the final answer is: $\boxed{{answer}}$. I hope it is correct.

Where [answer] is just the final number or expression that solves the problem.

Problem: {dt["problem"]}
'''.strip()
        
        if forward_model == "OpenMath2":
            prompt = f'''<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{query}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n'''
        elif forward_model == "Qwen_Math":
            prompt = f"""<|im_start|>system\nPlease reason step by step, and put your final answer within \\boxed{{}}.<|im_end|>\n<|im_start|>user\n{dt["problem"]}<|im_end|>\n<|im_start|>assistant\n"""
        elif forward_model == "DS_Math":
            prompt = f"""User: {dt["problem"]}\nPlease reason step by step, and put your final answer within \\boxed{{}}.\n\nAssistant:"""

        dev_data.append({
            'question': prompt,
            'level': dt['level'],
            'answer': dt['answer'],
            'response': dt['solution'],
        })
    
    prompts = [x['question'] for x in dev_data]
    return dev_data, prompts


def load_and_process_gsm8k(N=-1):
    test = load_dataset('../data/gsm8k', 'main', split='test')
    print("load gsm8k")
    # test = pd.read_parquet('../data/gsm8k/test.parquet').to_dict()
    print(test[0])
    print(len(test))

    system = ""
    
    dev_data = []
    for dt in test:
        question = dt["question"]
        answer = dt["answer"]
        if N > 0 and len(dev_data) >= N: break
        query = f"""Given the following problem, reason and give a final answer to the problem.
  Problem: {question}
  Your response should end with "The final answer is \boxed{{[answer]}}" where [answer] is the response to the problem."""
        
        if forward_model == "OpenMath2":
            prompt = f'''<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{query}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n'''
        elif forward_model == "Qwen_Math":
            prompt = f"""<|im_start|>system\nPlease reason step by step, and put your final answer within \\boxed{{}}.<|im_end|>\n<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"""
        elif forward_model == "DS_Math":
            prompt = f"""User: {dt["problem"]}\nPlease reason step by step, and put your final answer within \\boxed{{}}.\n\nAssistant:"""

        dev_data.append({
            'question': prompt,
            # 'question': dt["question"],
            'answer': answer,
        })
    
    prompts = [x['question'] for x in dev_data]
    
    return dev_data, prompts


def load_and_process_AIME24(N=-1):
    test = load_dataset('../data/aime24', split='train')
    if N > 0 and N < len(test):
        test = random.sample(list(test), N)
    system = ""
    dev_data = []
    for dt in test:
        if N > 0 and len(dev_data) >= N: break

        query = f'''
Solve the following math problem efficiently and clearly:

- For simple problems (2 steps or fewer):
Provide a concise solution with minimal explanation.

- For complex problems (3 steps or more):
Use this step-by-step format:

## Step 1: [Concise description]
[Brief explanation and calculations]

## Step 2: [Concise description]
[Brief explanation and calculations]

...

Regardless of the approach, always conclude with:

Therefore, the final answer is: $\boxed{{answer}}$. I hope it is correct.

Where [answer] is just the final number or expression that solves the problem.

Problem: {dt["Problem"]}
'''.strip()
        
        if forward_model == "OpenMath2":
            prompt = f'''<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{query}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n'''
        elif forward_model == "Qwen_Math":
            prompt = f"""<|im_start|>system\nPlease reason step by step, and put your final answer within \\boxed{{}}.<|im_end|>\n<|im_start|>user\n{dt["Problem"]}<|im_end|>\n<|im_start|>assistant\n"""
        elif forward_model == "DS_Math":
            prompt = f"""User: {dt["Problem"]}\nPlease reason step by step, and put your final answer within \\boxed{{}}.\n\nAssistant:"""
        
        dev_data.append({
            'question': prompt,
            # 'question': dt["Problem"],
            'answer': dt['Answer'],
        })
    
    prompts = [x['question'] for x in dev_data]
    
    return dev_data, prompts


def load_and_process_AMC23(N=-1):
    test = load_dataset('../data/amc23', split='test')
    if N > 0 and N < len(test):
        test = random.sample(list(test), N)
    system = ""
    dev_data = []
    for dt in test:
        if N > 0 and len(dev_data) >= N: break

        query = f'''
Solve the following math problem efficiently and clearly:

- For simple problems (2 steps or fewer):
Provide a concise solution with minimal explanation.

- For complex problems (3 steps or more):
Use this step-by-step format:

## Step 1: [Concise description]
[Brief explanation and calculations]

## Step 2: [Concise description]
[Brief explanation and calculations]

...

Regardless of the approach, always conclude with:

Therefore, the final answer is: $\boxed{{answer}}$. I hope it is correct.

Where [answer] is just the final number or expression that solves the problem.

Problem: {dt["question"]}
'''.strip()
        
        if forward_model == "OpenMath2":
            prompt = f'''<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{query}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n'''
        elif forward_model == "Qwen_Math":
            prompt = f"""<|im_start|>system\nPlease reason step by step, and put your final answer within \\boxed{{}}.<|im_end|>\n<|im_start|>user\n{dt["question"]}<|im_end|>\n<|im_start|>assistant\n"""
        elif forward_model == "DS_Math":
            prompt = f"""User: {dt["question"]}\nPlease reason step by step, and put your final answer within \\boxed{{}}.\n\nAssistant:"""
                    
        dev_data.append({
            'question': prompt,
            # 'question': dt["question"],
            'answer': dt['answer'],
        })
    
    prompts = [x['question'] for x in dev_data]
    
    return dev_data, prompts


def calculate_output_probability(llm_model, question_ids, answer_ids):
    """
    Calculates the log-probability of the output_ids sequence given the input_ids sequence.

    Args:
        llm_model (LLM): The initialized vllm.LLM model.
        question_ids (List[int]): The input token IDs (context).
        answer_ids (List[int]): The output token IDs (to evaluate probability).

    Returns:
        float: The log-probability of the output sequence.
    """
    # Concatenate input and output IDs for conditioning
    combined_ids = answer_ids + question_ids   # Include all but the last token of output_ids
    target_ids = question_ids  # Target tokens we want to calculate probabilities for

    # Get logits for the combined sequence
    torch.cuda.empty_cache()
    logits = llm_model.forward(torch.tensor([combined_ids]).cuda()).logits

    # Extract the logits for the output tokens
    output_logits = logits[0, len(answer_ids)-1:-1, :]  # Focus on logits for output_ids only
    # probs = F.softmax(output_logits, dim=-1)  # Shape: [sequence_length, vocab_size]
    # seq_probs = probs[torch.arange(output_logits.size(0)), target_ids]  # Shape: [sequence_length]

    # # Calculate probabilities for the actual output tokens
    # log_prob = torch.sum(torch.log(seq_probs + 1e-20)).item()  # Calculate the log-probability of the output sequence
    log_probs = F.log_softmax(output_logits, dim=-1)
    seq_log_probs = log_probs[torch.arange(output_logits.size(0)), target_ids]
    log_prob = torch.sum(seq_log_probs).item()

    return log_prob  # Return the total log-probability of the output sequence


def generate_flm_output_hf(prompts, output_file_path, batch_size=4):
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


def generate_flm_output_vllm(prompts, model_name=model_name, output_file_path="./outputs/flm_output_with_probs.json", split_size=6):
    ## init model ##
    flm_model, flm_tokenizer, flm_sampling_params_map = load_model_and_tokenizer_vllm(model_name, tokenizer_name, reverse=False)
    input_ids = [flm_tokenizer(x, add_special_tokens=False, truncation=False)['input_ids'] for x in prompts]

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


def generate_flm_output_avior(prompts, model_name, output_file_path):
    results = []
    for prompt in tqdm(prompts):
        result = chat_completion_with_logits(prompt, model_name)
        results.append({"text":[i['text'] for i in result], "logits":[i['logits'] for i in result]})
    json_dump(results, output_file_path)


def score_by_blm(prompts, input_file, output_file):
    blm_model, tokenizer = load_model_and_tokenizer_hf(model_name_reverse, tokenizer_name, reverse=True, quant=True)
    flm_output = json_load(input_file)

    backward_output_ids = [tokenizer.encode("QUESTION: " + x, add_special_tokens=False)[::-1] for x in prompts]

    results = []
    for index, response in enumerate(tqdm(flm_output)):
        outputs_with_probs = []
        text_list = response['text']
        logits_list = response['logits']
        output_ids = backward_output_ids[index]

        flm_output_with_probs = [(t, l) for t,l in zip(text_list, logits_list)]
        backward_input_ids = [tokenizer.encode("\n\n\nANSWER:\n" + x + EOD_TOKEN, add_special_tokens=False)[::-1] for x in text_list]

        # Calculate the log-probabilities of the FLM outputs given the input
        for idx, answer_ids in enumerate(backward_input_ids):
            # print("text: ", text_list[idx])
            # print("length: ", len(answer_ids)+len(output_ids))
            # if len(answer_ids) + len(output_ids) > 1024:
            #     continue
            blm_logits = calculate_output_probability(blm_model, output_ids, answer_ids)
            outputs_with_probs.append((text_list[idx],  logits_list[idx], logits_list[idx]+blm_logits))
        
        ranked_outputs = sorted(flm_output_with_probs, key=lambda x: x[-1], reverse=True)
        reranked_outputs = sorted(outputs_with_probs, key=lambda x: x[-1], reverse=True)
        results.append({"instruction": prompts[index], "rlm_scored": ranked_outputs[0], "blm_scored": reranked_outputs[0], "rlm_rank": ranked_outputs, "blm_rank": reranked_outputs})

        json_dump(results, output_file)


def evaluate_win_rate(input_file, single=True):
    data = json_load(input_file)
    flm_win = 0
    blm_win = 0
    tie = 0
    single_prompt_template = """[Instruction]
    Please act as an impartial judge and evaluate the quality of the response provided by an AI assistant to the user question displayed below. Your evaluation should consider factors such as the helpfulness, relevance, accuracy, depth, creativity, and level of detail of the response. Begin your evaluation by providing a short explanation. Be as objective as possible. After providing your explanation, you must rate the response on a scale of 1 to 10 by strictly following this format: \"[[rating]]\", for example: \"Rating: [[5]]\".
    
    [Question]
    {question}
    
    [The Start of Assistant's Answer]
    {answer}
    [The End of Assistant's Answer]"""

    pair_prompt_template = """Please act as an impartial judge and evaluate the quality of the responses provided by two AI assistants to the user question displayed below. You should choose the assistant that follows the user's instructions and answers the user's question better. Your evaluation should consider factors such as the helpfulness, relevance, accuracy, depth, creativity, and level of detail of their responses. Begin your evaluation by comparing the two responses and provide a short explanation. Avoid any position biases and ensure that the order in which the responses were presented does not influence your decision. Do not allow the length of the responses to influence your evaluation. Do not favor certain names of the assistants. Be as objective as possible. After providing your explanation, output your final verdict by strictly following this format: \"[[A]]\" if assistant A is better, \"[[B]]\" if assistant B is better, and \"[[C]]\" for a tie.
    [User Question]
    {question}
    
    [The Start of Assistant A's Answer]
    {answer_a}
    [The End of Assistant A's Answer]
    
    [The Start of Assistant B's Answer]
    {answer_b}
    [The End of Assistant B's Answer]
    """

    for index, response in enumerate(tqdm(data)):
        instruction = response['instruction']
        flm_response = response['rlm_scored'][0]
        blm_response = response['blm_scored'][0]
        if flm_response == blm_response:
            tie += 1
            continue

        if single == True:
            prompt_a = single_prompt_template.format(question=instruction, answer=flm_response)
            prompt_b = single_prompt_template.format(question=instruction, answer=blm_response)

            try:
                # result_a = chat_completion(prompt_a, "LLAMA_3_405B")
                result_a, price = generate_chatgpt_response(prompt_a, "gpt-4o")
                print(prompt_a, result_a)

                result_a = result_a.split("Rating:")[1].strip().replace("[[", "").replace("]]", "")
                result_a = int(result_a)

                # result_b = chat_completion(prompt_b, "LLAMA_3_405B")
                result_b, price = generate_chatgpt_response(prompt_b, "gpt-4o")
                print(prompt_b, result_b)

                result_b = result_b.split("Rating:")[1].strip().replace("[[", "").replace("]]", "")
                result_b = int(result_b)

            except:
                continue

            if result_a < result_b:
                blm_win += 1
            elif result_a == result_b:
                tie += 1
            else:
                flm_win += 1
        else:

            # prompt = pair_prompt_template.replace("[Instruction]", instruction).replace("[Insert model A answer]", flm_response).replace("[Insert model B answer]", blm_response)
            # prompt = pair_prompt_template.replace("[Instruction]", instruction).replace("[Insert model A answer]", blm_response).replace("[Insert model B answer]", flm_response) # reverse model answers to check positional bias
            prompt = pair_prompt_template.format(question=instruction, answer_a=flm_response, answer_b=blm_response)
            # prompt = pair_prompt_template.format(question=instruction, answer_a=blm_response, answer_b=flm_response) # reverse model answers to check positional bias
            try:
                # result = chat_completion(prompt, "LLAMA_3_405B")
                result, price = generate_chatgpt_response(prompt, "gpt-4o")
                print(prompt, result)

            except:
                continue

            if "[[B]]" in result:
                blm_win += 1
            elif "[[A]]" in result:
                flm_win += 1
            else:
                tie += 1
    
        print("FLM wins:", flm_win)
        print("Blm wins:", blm_win)
        print("Tie: ", tie)


def math_evaluation(file_path, dev_data):
    data = json_load(file_path)
    correct_flm = 0
    correct_blm = 0
    total = 0

    for index, dt in tqdm(enumerate(data)):
        sequence_flm = dt['rlm_scored'][0]
        sequence_blm = dt['blm_rank'][0][0]

        ground_truth = str(dev_data[index]['answer'])

        if math_equal(extract_answer(sequence_flm), extract_answer(ground_truth), ):
            correct_flm += 1

        if math_equal(extract_answer(sequence_blm), extract_answer(ground_truth),):
            correct_blm += 1


        total += 1

    accuracy_flm = correct_flm / total if total > 0 else 0
    accuracy_blm = correct_blm / total if total > 0 else 0
    print("Accuracy flm: ", accuracy_flm)
    print("Accuracy blm: ", accuracy_blm)
    print("Total: ", total)


def greedy_search_evaluation(file_path, dev_data):
    data = json_load(file_path)
    correct_flm = 0
    total = 0
    for index, dt in tqdm(enumerate(data)):
        ground_truth = dev_data[index]['answer']
        if ground_truth in dt['greedy_search_response']:
            correct_flm += 1
        total += 1
    
    print("Accuracy flm: ", correct_flm / total)



def gsm8k_evaluation(file_name, dev_data):
    data = json_load(file_name)

    correct_flm = 0
    correct_blm = 0
    total = 0

    for index, dt in tqdm(enumerate(data)):
        sequence_flm = dt['rlm_scored'][0]
        sequence_blm = dt['blm_rank'][0][0]
        ground_truth = dev_data[index]['answer']

        if "####" not in str(ground_truth.lower()):
            continue
        answer = ground_truth.split("####")[-1].strip()
        
        if math_equal(extract_answer(sequence_flm), answer):
            correct_flm += 1

        if math_equal(extract_answer(sequence_blm), answer):
            correct_blm += 1

        total += 1

    accuracy_flm = correct_flm / total if total > 0 else 0
    accuracy_blm = correct_blm / total if total > 0 else 0
    print("Accuracy flm: ", accuracy_flm)
    print("Accuracy blm: ", accuracy_blm)
    print("Total: ", total)


def gsm8k_upper_bound(file_name, dev_data):
    data = json_load(file_name)

    total_recall = 0
    total = 0

    for index, dt in tqdm(enumerate(data)):
        sequence_flm = dt['text']
        cur_recall = 0
        ground_truth = dev_data[index]['answer']

        if "####" not in ground_truth.lower():
            continue

        answer = ground_truth.split("####")[-1].strip()
        
        for res in sequence_flm:
            if math_equal(extract_answer(res), answer):
                cur_recall = 1
                break

        total_recall += cur_recall
        total += 1

    recall = total_recall / total if total > 0 else 0
    print("Recall: ", recall)
    print("total: ", total)

def scale_logits(input_file,output_file):
    flm_tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
    blm_tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
    data = json_load(input_file)
    
    for index, response in enumerate(data):
        blm_rank = response['blm_rank']
        instruction = response['instruction']
        question_len = len(blm_tokenizer.encode(instruction))
        for idx, item in enumerate(blm_rank):
            blm_score = item[2] - item[1]
            output_len = len(flm_tokenizer.encode(item[0]))
            normalized_flm_score = item[1] / output_len
            normalized_blm_score = blm_score / question_len
            normalized_flm_score = item[1] 
            normalized_blm_score = blm_score
            final_score = 1*normalized_flm_score + normalized_blm_score
            item.append(final_score)

        response["blm_rank"].sort(key=lambda x: x[-1], reverse=True)

    json_dump(data, output_file)


def greedy_search(prompts, maxlen, dev_data, output_file):
    flm_model, flm_tokenizer, flm_sampling_params_map = load_model_and_tokenizer_vllm(model_name, model_name, reverse=False)
    blm_model, blm_tokenizer = load_model_and_tokenizer_hf(model_name_reverse, tokenizer_name, reverse=True, quant=True)

    results = []
    all_correct = 0
    total = 0

    if os.path.exists(output_file):
        processed_exps = json_load(output_file)
        processed_prompts_dict = {x['instruction']: x['greedy_search_response'] for x in processed_exps}
    else:
        processed_prompts_dict = {}
        
    # Process input_ids in smaller chunks
    for index in tqdm(range(0, len(prompts))):
        total += 1
        
        current_input = prompts[index]
        generated_text = ""
        ground_truth = dev_data[index]['answer']
        if dataset.lower() == "gsm8k":
            ground_truth = ground_truth.split("####")[-1].strip()

        if prompts[index] in processed_prompts_dict.keys():
            results.append({"instruction": prompts[index], "greedy_search_response": processed_prompts_dict[prompts[index]]})
            if ground_truth in processed_prompts_dict[prompts[index]]:
                all_correct += 1
            continue

        while True:
            input_ids = flm_tokenizer.encode(current_input)

            if len(input_ids)>=maxlen:
                break

            # Generate output for each chunk
            generator = flm_model.generate(
                prompt_token_ids=input_ids,
                sampling_params=flm_sampling_params_map,
                )

            candidate_outputs = []
            for output in generator[0].outputs:
                decoded = flm_tokenizer.decode(output.token_ids, skip_special_tokens=True) 
                candidate_outputs.append((decoded+"\n\n", output.cumulative_logprob))

            if len(candidate_outputs) == 0:
                break

            scores = []
            blm_input_ids = blm_tokenizer.encode(current_input)
            for candidate in candidate_outputs:
                score = calculate_output_probability(blm_model, blm_input_ids, blm_tokenizer.encode(candidate[0]))
                # scores.append(candidate[1]/len(input_ids) + score/len(blm_tokenizer.encode(candidate[0])))
                scores.append(score/len(blm_tokenizer.encode(candidate[0])))

            best_candidate = candidate_outputs[np.argmax(scores)]
            current_input += best_candidate[0]
            # updated_output
            generated_text += best_candidate[0]

        if ground_truth in generated_text:
            all_correct += 1


        print()
        print("Accuracy: ", all_correct / total)
        print()
        results.append({"instruction": prompts[index], "greedy_search_response": generated_text})
        json_dump(results, output_file)

    return generated_text


def calculate_upper_bound(input_file,):
    data = json_load(input_file)
    total_recall = 0
    total = 0

    for index, dt in tqdm(enumerate(data)):
        text_array = dt['text']
        ground_truth = str(dev_data[index]['answer'])
        cur_recall = 0
        for text in text_array:
            if math_equal(extract_answer(text), extract_answer(ground_truth)):
                cur_recall = 1
                break

        total_recall += cur_recall
        total += 1

    recall = total_recall / total if total > 0 else 0
    print("Recall: ", recall)


def evaluate_reasoning(file_path):
    # evaluate_win_rate("./outputs/math_rlm_vanilla_llama8B_NO_INSTRUCT_output_alpaca.json", single=True)

    scale_logits(file_path, "./outputs/tmp.json")
    if dataset.lower() == "gsm8k":
        gsm8k_evaluation("./outputs/tmp.json", dev_data)
    else:
        math_evaluation("./outputs/tmp.json", dev_data)

def majority_vote(intput_file, dev_data):
    data = json_load(intput_file)
    correct_flm = 0
    total = 0

    for index, dt in tqdm(enumerate(data)):
        sequence_flm = dt['text']
        result_dict = {}
        for i in sequence_flm:
            answer = extract_answer(i)
            if answer in result_dict.keys():
                result_dict[answer] += 1
            else:
                result_dict[answer] = 1
        # get the most frequent answer
        print(result_dict)
        result = max(result_dict, key=result_dict.get)
        print(result)
        ground_truth = dev_data[index]['answer']
        if "dataset" == "gsm8k":
            ground_truth = ground_truth.split("####")[-1].strip()

        if math_equal(result, extract_answer(str(ground_truth))):
            correct_flm += 1
        total += 1

    accuracy_flm = correct_flm / total if total > 0 else 0
    print("Accuracy flm: ", accuracy_flm)
    print("Total: ", total)


if __name__ == '__main__':
    if "math" in dataset.lower():
        dev_data, prompts = load_and_process_MATH(N=N)
    elif "alpaca" in dataset.lower():
        dev_data, prompts = load_and_process_alpaca_eval(N=N)
    elif "gsm8k" in dataset.lower():
        dev_data, prompts = load_and_process_gsm8k(N=N)
    elif "aime24" in dataset.lower():
        dev_data, prompts = load_and_process_AIME24(N=N)
    elif "amc23" in dataset.lower():
        dev_data, prompts = load_and_process_AMC23(N=N)

    # print("finish loading data")

    # generate_flm_output_hf(prompts,"./outputs/OpenMath2_output_MATH_32.json")
    # generate_flm_output_vllm(prompts, model_name, f"./outputs/{forward_model}_output_{dataset}_panelty1_temp7.json")
    # generate_flm_output_avior(prompts, "LLAMA_3_8B", "./outputs/llama8b_instruct_output_MATH.json")

    score_by_blm(prompts, f"./outputs/{forward_model}_output_{dataset}_panelty1_temp7.json", f"./outputs/{forward_model}/{reverse_model}_{forward_model}_output_{dataset}_panelty1_temp7.json")
    
    # evaluate_reasoning(f"./outputs/{forward_model}/{reverse_model}_{forward_model}_output_{dataset}.json")

    # greedy_search(prompts, 512, dev_data, f"./outputs/new_cal/greedy_search_{forward_model}.json")

    # majority_vote(f"./outputs/{forward_model}_output_{dataset}.json", dev_data)

    # calculate_upper_bound(f"./outputs/{forward_model}_output_{dataset}_panelty1_temp7.json")
    # gsm8k_upper_bound(f"./outputs/{forward_model}_output_{dataset}.json", dev_data)

    # from huggingface_hub import HfApi
    # api = HfApi()

    # for dirname in tqdm([
    #     "<local-path-to-math-finetuned-RLM>"
    # ]):
    #     for fname in [
    #     'config.json',
    #     'generation_config.json',
    #     'model.safetensors.index.json',
    #     "special_tokens_map.json",
    #     "tokenization_neo.py",
    #     "tokenizer.model",
    #     'tokenizer_config.json',
    #     'model-00001-of-00004.safetensors',
    #     'model-00002-of-00004.safetensors',
    #     'model-00003-of-00004.safetensors',
    #     'model-00004-of-00004.safetensors',
    #     'trainer_state.json',
    #     'training_args.bin',
    #     'added_tokens.json',
    # ]:
    #         if not os.path.exists(f"{dirname}/{fname}"): continue
    #         api.upload_file(
    #             path_or_fileobj=f"{dirname}/{fname}",
    #             path_in_repo=f"./{fname}",
    #             repo_id="PKU-ONELab/Reverse_Model_Math_Hard"
    #         )
