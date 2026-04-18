N = 1000
# gpus = [7,6,5,4]
gpus = [6]
EOD_TOKEN = "<|EOD|>"
EOD_TOKEN_ID = 64002
dataset = 'MATH'
model_name = "Corning/Reverse-Model-7B-348B"
# model_name = "meta-llama/Llama-2-7b-hf"
# model_name = "meta-llama/Llama-3.1-8B"
test_fname = './data/mmlu_test.json'
out_filename = f'./outputs/{dataset}_{N}_reverse_sc.json'
eval_params_map = {
    "n": 16,
    "temperature": 0.7,
    "max_tokens": 512,
    "logprobs": 16,
    "repetition_penalty": 1.2,
    "stop": ['</s>'],
}
import re

import os
os.environ['CUDA_VISIBLE_DEVICES'] = ','.join([str(x) for x in gpus])

import json
import codecs
from tqdm import tqdm
from typing import List
from datasets import load_dataset

from transformers import AutoTokenizer, LlamaTokenizer, LlamaTokenizerFast
from vllm import LLM, EngineArgs, SamplingParams
from vllm.outputs import RequestOutput


json_load = lambda x: json.load(codecs.open(x, 'r', encoding='utf-8'))
json_dump = lambda d, p: json.dump(d, codecs.open(p, 'w', 'utf-8'), indent=2, ensure_ascii=False)


def _get_token_ids(tokenizer: AutoTokenizer, sent: str, eos: str = ""):
    if isinstance(tokenizer, (LlamaTokenizer, LlamaTokenizerFast)):
        return tokenizer.encode('\n' + sent + eos, add_special_tokens=False)[2:] 
    return tokenizer.encode(tokenizer.eos_token + sent + eos, add_special_tokens=False)[1:]


def _decode_output(tokenizer: AutoTokenizer, outputs: List[RequestOutput], reverse: bool = True):
    output_ids = [[(o.token_ids[::-1] if reverse else o.token_ids) for o in x.outputs] for x in outputs]
    if eval_params_map['n'] == 1:
        output_ids = [x[0] for x in output_ids]
        return tokenizer.batch_decode(output_ids, skip_special_tokens=False)
    return [tokenizer.batch_decode(x, skip_special_tokens=False) for x in tqdm(output_ids)]


def load_model_and_tokenizer(model_path, reverse=True):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    stop_token_id = tokenizer.bos_token_id if reverse else tokenizer.eos_token_id
    
    engine_args = EngineArgs(
        model=model_path,
        swap_space=32,
        seed=0,
        enable_prefix_caching=True,
        trust_remote_code=True,
        tensor_parallel_size=len(gpus),
    )
    model = LLM(**engine_args.__dict__)
    sampling_params_map = SamplingParams(stop_token_ids=[stop_token_id], **eval_params_map)
    
    return model, tokenizer, sampling_params_map


def preprocess_and_tokenize_data(fname, tokenizer, reverse=True, N=-1):
    options = 'ABCDEFG'
    testdata = json_load(fname)
    testdata = testdata[:N] if N > 0 else testdata
    # prompts = [x['response'] for x in testdata]
    prompts = [x['response'].replace('{option}', ', "{}. {}", '.format(options[x["answer"]], x["choices"][x["answer"]])) for x in testdata]
    if reverse:
        # return [_get_token_ids(tokenizer, x, tokenizer.eos_token)[::-1] for x in prompts]
        return prompts, [tokenizer.encode(x + EOD_TOKEN, add_special_tokens=False)[::-1] for x in tqdm(prompts)]
        # return prompts, [tokenizer.encode(x, add_special_tokens=False)[::-1] for x in tqdm(prompts)]
    import ipdb; ipdb.set_trace()


def load_and_process_mmlu_forward(tokenizer: AutoTokenizer, N=-1):
    options = 'ABCDEFG'
    data = load_dataset('cais/mmlu', 'all', split='dev')
    dev_data = []
    for dt in data:
        if N > 0 and len(dev_data) >= N: break
        init = f'The following is a multiple choice question about {dt["subject"]}.'
        question = dt['question'] + '\n' + '\n'.join([f'({options[i]}) {c}' for i, c in enumerate(dt['choices'])])
        dev_data.append({
            # 'prompt': init + '\n\n' + question + '\nAnswer:',
            'prompt': init + '\n\n' + question + '\n\nAnswer: Let\'s think step by step.',
            'response': options[dt['answer']],
            'answer': dt['answer'],
            'subject': dt['subject'],
        })
    
    prompts = [x['prompt'] for x in dev_data]
    input_ids = [tokenizer.encode(x) for x in prompts]
    
    return dev_data, input_ids


def load_and_process_mmlupro_forward(tokenizer: AutoTokenizer, N=-1):
    options = 'ABCDEFGHIJKLMNOPQRST'
    valid = load_dataset('TIGER-Lab/MMLU-Pro', split='validation')
    valid_dict = {}
    for dt in valid:
        cat = dt['category']
        if cat not in valid_dict:
            valid_dict[cat] = []
        question = 'Question:\n{}\nOptions:\n{}'.format(
            dt["question"],
            '\n'.join([f'({options[i]}) {o}' for i, o in enumerate(dt['options'])])
        )
        answer = ':'.join(dt['cot_content'].split(':')[1:]).strip()
        valid_dict[cat].append(question + '\nAnswer:\n' + answer)
    
    test = load_dataset('TIGER-Lab/MMLU-Pro', split='test')
    dev_data = []
    for dt in test:
        if N > 0 and len(dev_data) >= N: break
        init = f'The following are multiple choice questions about {dt["category"]}.'
        question = 'Question:\n{}\nOptions:\n{}'.format(
            dt["question"],
            '\n'.join([f'({options[i]}) {o}' for i, o in enumerate(dt['options'])])
        )
        examples = '\n\n'.join(valid_dict[dt['category']])
        dev_data.append({
            'prompt': init + '\n\n' + examples + '\n\n' + question + '\nAnswer:\n',
            # 'prompt': init + '\n\n' + question + '\n\nAnswer:\nLet\'s think step by step.',
            'response': dt['answer'],
            'question_id': dt['question_id'],
            'category': dt['category'],
        })
    
    prompts = [x['prompt'] for x in dev_data]
    input_ids = [tokenizer.encode(x) for x in prompts]
    
    return dev_data, input_ids


def load_and_process_mmlupro_reverse(tokenizer: AutoTokenizer, N=-1):
    options = 'ABCDEFGHIJKLMNOPQRST'
    valid = load_dataset('TIGER-Lab/MMLU-Pro', split='validation')
    valid_dict = {}
    for dt in valid:
        cat = dt['category']
        if cat not in valid_dict:
            valid_dict[cat] = []
        question = 'Question:\n{}\nOptions:\n{}'.format(
            dt["question"],
            '\n'.join([f'({options[i]}) {o}' for i, o in enumerate(dt['options'])])
        )
        answer = ':'.join(dt['cot_content'].split(':')[1:]).strip()
        valid_dict[cat].append('Answer:\n' + answer + '\n' + question)
    
    test = load_dataset('TIGER-Lab/MMLU-Pro', split='test')
    
    import random
    random.seed(0)
    if N > 0:
        test = random.sample(list(test), N)
    
    dev_data = []
    for dt in test:
        if N > 0 and len(dev_data) >= N: break
        init = f'The above are answers to corresponding multiple choice questions about {dt["category"]}.'
        question = 'Question:\n{}\nOptions:\n{}'.format(
            dt["question"],
            '\n'.join([f'({options[i]}) {o}' for i, o in enumerate(dt['options'])])
        )
        examples = '\n\n'.join(valid_dict[dt['category']])
        dev_data.append({
            'prompt': f'The answer is ({dt["answer"]}).\n' + question + '\n\n' + examples + '\n\n' + init,
            'response': dt['answer'],
            'question_id': dt['question_id'],
            'category': dt['category'],
        })
    
    prompts = [x['prompt'] for x in dev_data]

    input_ids = [tokenizer.encode(x + EOD_TOKEN, add_special_tokens=False)[::-1] for x in prompts]
    
    return dev_data, input_ids


def load_and_process_MATH_reverse(tokenizer: AutoTokenizer, N=-1):
    valid = load_dataset('lighteval/MATH', 'all', split='train')
    valid_dict = {}
    for dt in valid:
        type = dt['type']
        if dt['type'] not in valid_dict.keys():
            valid_dict[type] = []
        question = dt["problem"]
        answer_match = re.search(r'\\boxed\{(.*?)\}', dt['solution'])
        if answer_match:
            answer = answer_match.group(1).strip()
        else:
            answer = dt['solution'].split('\\boxed{')[-1].strip().split("}")[0].strip()
        
        valid_dict[type].append('Answer: \n####' + answer + '\nThought: ' + dt['solution'] + '\nQuestion: ' + question)
    
    test = load_dataset('lighteval/MATH', 'all', split='test')
    
    import random
    random.seed(42)
    if N > 0:
        test = random.sample(list(test), N)
    
    dev_data = []
    for dt in test:
        if N > 0 and len(dev_data) >= N: break
        init = f'The above questions are answered with step-by-step reasoning process.'
        question = dt["problem"]
        examples = '\n\n'.join(random.sample(valid_dict[dt['type']], 5))
        dev_data.append({
            'prompt': '\nQuestion: ' + question + '\n\n' + examples + '\n\n' + init,
            'question': dt["problem"],
            'level': dt['level'],
            'type': dt['type'],
            'response': dt['solution'],
        })
    
    prompts = [x['prompt'] for x in dev_data]
    input_ids = [tokenizer.encode(x + EOD_TOKEN, add_special_tokens=False)[::-1] for x in prompts]
    
    return dev_data, input_ids


def load_and_process_gsm8k_reverse(tokenizer: AutoTokenizer, N=-1):
    valid = load_dataset('openai/gsm8k', 'main', split='train')
    valid_set = []
    for dt in valid:
        question = dt["question"]
        answer = dt['answer']
        valid_set.append('Answer: \n####' + dt['answer'].split("####")[-1] + '\nThought: ' + dt['answer'].split("####")[0] + '\nQuestion: ' + question)
    
    test = load_dataset('openai/gsm8k', 'main', split='test')
    
    import random
    random.seed(42)
    if N > 0:
        test = random.sample(list(test), N)
    
    dev_data = []
    for dt in test:
        if N > 0 and len(dev_data) >= N: break
        # init = f'Answer the above questions. Let\'s think step by step.'
        init = f'The above questions are answered with step-by-step reasoning process.'

        question = dt["question"]
        examples = '\n\n'.join(random.sample(valid_set, 8))
        dev_data.append({
            # 'prompt': 'Question: ' + question + '\n\n' + examples + '\n\n' + init,
            'prompt': 'Question: ' + question + '\n\n' + examples,
            'question': dt["question"],
            'response': dt['answer'],
        })
    
    prompts = [x['prompt'] for x in dev_data]
    input_ids = [tokenizer.encode(x + EOD_TOKEN, add_special_tokens=False)[::-1] for x in prompts]
    
    return dev_data, input_ids


def load_and_process_winograde_reverse(tokenizer: AutoTokenizer, N=-1):
    valid = load_dataset('openai/gsm8k', split='validation')
    valid_set = []
    for dt in valid:
        question = dt["question"]
        answer = dt['sentence']
        valid_set.append('Answer: \n' + dt['answer'] + '\nOption1:' + dt['option1'] + "\nOption2: " + dt['option2'] + '\nQuestion: ' + question)
    
    test = load_dataset('Pranjal4554/winograde', split='test')
    
    import random
    random.seed(42)
    if N > 0:
        test = random.sample(list(test), N)
    
    dev_data = []
    for dt in test:
        if N > 0 and len(dev_data) >= N: break
        # init = f'Answer the above questions. Let\'s think step by step.'
        init = f'The above questions are answered.'

        question = dt["question"]
        examples = '\n\n'.join(random.sample(valid_set, 5))
        dev_data.append({
            'prompt': '\nOption1:' + dt['option1'] + "\nOption2: " + dt['option2'] + '\nQuestion: ' + question + '\n\n' + examples + '\n\n' + init,
            'question': dt["question"],
            'response': dt['answer'],
        })
    
    prompts = [x['prompt'] for x in dev_data]
    input_ids = [tokenizer.encode(x + EOD_TOKEN, add_special_tokens=False)[::-1] for x in prompts]
    
    return dev_data, input_ids

def eval_gsm8k(file_name):
    with open(file_name, 'r') as f:
        data = json.load(f)

    correct_count = 0
    total_count = 0

    for item in data:
        total_count += 1
        response = "\n".join(item['response'])
        if "answer" not in response.lower():
            continue
        answer = item['answer'].split("####")[-1].strip()
        
        response_parts = response.split("Answer:")
        prediction = response_parts[-1].strip().split("Thought:")[0].strip()

        # 判断答案是否相等
        if answer in prediction:
            print("ground truth: ", answer)
            print("prediction: ", prediction)
            print("")
            correct_count += 1

    # 计算准确率
    accuracy = correct_count / total_count if total_count > 0 else 0
    print("accuracy: ", accuracy) 


def eval_math(file_name):
    with open(file_name, 'r') as f:
        data = json.load(f)

    correct_count = 0
    total_count = 0

    for item in data:
        total_count += 1

        answer_match = re.search(r'\\boxed\{(.*?)\}', item['answer'])
        if answer_match:
            answer = answer_match.group(1).strip()
        else:
            answer = item['answer'].split('\\boxed{')[-1].strip().split("}")[0].strip()

        # 提取模型预测的答案，取最后一个“####”和“\n”之间的内容
        response = "\n".join(item['response'])

        if "Answer:" not in item['response']:
            continue
        if "Thought:" not in item['response']:
            continue

        response_parts = response.split("Answer: \n####")
        prediction = response_parts[-1].strip()

        # 判断答案是否相等
        if answer in prediction:
            print("xxxxxxxxxx")
            print("ground truth: ", answer)
            print("prediction: ", prediction)
            correct_count += 1

    # 计算准确率
    accuracy = correct_count / total_count if total_count > 0 else 0
    print("accuracy: ", accuracy) 


if __name__ == '__main__':
    # ############==== Forward ====############
    # ## init ##
    # model, tokenizer, sampling_params_map = load_model_and_tokenizer(model_name, reverse=False)
    # # dev_data, input_ids = load_and_process_mmlu_forward(tokenizer)
    # dev_data, input_ids = load_and_process_mmlupro_forward(tokenizer, N=N)
    # outputs = model.generate(
    #     prompt_token_ids=input_ids,
    #     sampling_params=sampling_params_map,
    # )
    # output_text = _decode_output(tokenizer, outputs, reverse=False)
    # # results = [{'prompt': p['prompt'], 'response': r, 'answer': p['answer'], 'subject': p['subject']} for p, r in zip(dev_data, output_text)]
    # results = [{'question_id': p['question_id'], 'prompt': p['prompt'], 'response': r, 'answer': p['response'], 'subject': p['category']} for p, r in zip(dev_data, output_text)]
    # json_dump(results, out_filename)
    # #########################################
    
    ############==== Reverse ====############
    ## init ##
    # model, tokenizer, sampling_params_map = load_model_and_tokenizer(model_name, reverse=True)
    # if dataset == 'mmlu':
    #     dev_data, input_ids = load_and_process_mmlupro_reverse(tokenizer, N=N)
    # elif dataset == 'MATH':
    #     dev_data, input_ids = load_and_process_MATH_reverse(tokenizer, N=N)
    # elif dataset == 'gsm8k':    
    #     dev_data, input_ids = load_and_process_gsm8k_reverse(tokenizer, N=N)
    # outputs = model.generate(
    #     prompt_token_ids=input_ids,
    #     sampling_params=sampling_params_map,
    # )
    # output_text = _decode_output(tokenizer, outputs)
    # if dataset == 'gsm8k':
    #     results = [{'question': p['question'], 'prompt': p['prompt'], 'response': r, 'answer': p['response']} for p, r in zip(dev_data, output_text)]
    # elif dataset == 'MATH':
    #     results = [{'question': p['question'], 'prompt': p['prompt'], 'level': p['level'], 'type': p['type'], 'response': r, 'answer': p['response']} for p, r in zip(dev_data, output_text)]

    # json_dump(results, out_filename)

    if dataset == 'MATH':
        eval_math(out_filename)
    elif dataset == 'gsm8k':
        eval_gsm8k(out_filename)
    
    #########################################
    
    # ############==== Reverse ====############
    # ## process data ##
    # prompts, input_ids = preprocess_and_tokenize_data(test_fname, tokenizer, N=N)

    # ## generate ##
    # outputs = model.generate(
    #     prompt_token_ids=input_ids,
    #     sampling_params=sampling_params_map,
    # )
    # output_text = _decode_output(tokenizer, outputs)
    # results = [{'prompt': p, 'response': r} for p, r in zip(prompts, output_text)]
    # json_dump(results, out_filename)
    # import ipdb; ipdb.set_trace()
    # #########################################
