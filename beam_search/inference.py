import os
import time
import argparse
from tqdm import tqdm
from typing import Any

import torch
from transformers import PreTrainedTokenizerBase, PreTrainedModel

from beam_search import BeamSearchScorer
from utils import (
    IGNORE_INDEX,
    seed_everything,
    load_model_and_tokenizer_hf,
    load_and_process_MATH,
    load_and_process_GSM8K,
    load_and_process_AIME24,
    load_and_process_AMC23,
    load_and_process_Openmath,
    jsonlines_load,
    jsonlines_dump,
    gather_log_probabilities,
    extract_answer, 
    math_equal, 
)


def prepare_forward_inputs_gsm8k(question: str, forward_tokenizer: PreTrainedTokenizerBase, system: str = ''):
    query = '''
Given the following problem, reason and give a final answer to the problem.
Problem: {problem}
Your response should end with "The final answer is \boxed{{[answer]}}" where [answer] is the response to the problem.
'''.strip().format(problem=question)
    prompt = f'''<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{query}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n'''
    inputs = forward_tokenizer(
        prompt,
        add_special_tokens=False,
        truncation=False,
        return_tensors='pt',
    )
    return inputs['input_ids'], inputs['attention_mask'].bool(), prompt


def prepare_forward_inputs(question: str, forward_tokenizer: PreTrainedTokenizerBase, system: str = '', rationale=None):
    query = '''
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

Problem: {problem}
'''.strip().format(problem=question)
    query = question
    prompt = f'''<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{query}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n'''
    if rationale is not None:
        prompt += rationale
    inputs = forward_tokenizer(
        prompt,
        add_special_tokens=False,
        truncation=False,
        return_tensors='pt',
    )
    return inputs['input_ids'], inputs['attention_mask'].bool(), prompt


def prepare_forward_inputs_flm(question: str, forward_tokenizer: PreTrainedTokenizerBase, system: str = '', rationale=None):
    prompt = f"""QUESTION:\n{question}\n\n\nANSWER:\n"""
    inputs = forward_tokenizer(
        prompt,
        add_special_tokens=True,
        truncation=False,
        return_tensors='pt',
    )
    return inputs['input_ids'], inputs['attention_mask'].bool(), prompt


@torch.no_grad()
def sample_candidates(
    forward_model: PreTrainedModel,
    forward_tokenizer: PreTrainedTokenizerBase,
    input_ids: torch.LongTensor,
    attention_mask: torch.BoolTensor,
    temperature: float = 0.7,
    num_return_sequences: int = 16,
    stop_strings=['\n\n', '<|eot_id|>'],
    repetition_penalty=1.0,
    max_length=1024,
    mini_batch_size: int = 1,
    mini_num_return_sequences: int = 2,
):
    stop_strings += [forward_tokenizer.eos_token]
    num_batches = (input_ids.size(0) + mini_batch_size - 1) // mini_batch_size
    
    new_logprobs, truncate_sequences, is_terminal = [], [], []
    for i in range(num_batches):
        batch_input_ids, batch_attention_mask = input_ids[i * mini_batch_size: (i + 1) * mini_batch_size], attention_mask[i * mini_batch_size: (i + 1) * mini_batch_size]
        num_call = num_return_sequences // mini_num_return_sequences
        
        for j in range(num_call):
            try:
                outputs = forward_model.generate(
                    input_ids=batch_input_ids,
                    attention_mask=batch_attention_mask,
                    stop_strings=stop_strings,
                    repetition_penalty=repetition_penalty,
                    max_new_tokens=max(max_length - input_ids.size(-1), 1),
                    tokenizer=forward_tokenizer,
                    pad_token_id=forward_tokenizer.pad_token_id,
                    eos_token_id=[forward_tokenizer.eos_token_id, forward_tokenizer.encode('<|eot_id|>')[-1]],
                    num_return_sequences=mini_num_return_sequences,
                    temperature=temperature,
                    do_sample=True,
                    return_dict_in_generate=True,
                    output_logits=True,
                    use_cache=True,
                )
                sequences = outputs.sequences[:, input_ids.size(-1):]
                logprobs = gather_log_probabilities(torch.stack(outputs.logits, dim=1), sequences)
                del outputs
                
                # calculate logprobs
                start_idx = len(truncate_sequences)
                for seq, logprob in zip(sequences, logprobs):
                    seq = seq[seq.ne(forward_tokenizer.eos_token_id).nonzero().squeeze(-1)]
                    truncate_sequences.append(seq)
                    new_logprobs.append(logprob[:seq.size(-1)].sum())
                
                # flag termination
                raw_generations = forward_tokenizer.batch_decode(sequences, skip_special_tokens=False)
                generations = forward_tokenizer.batch_decode(truncate_sequences[start_idx:], skip_special_tokens=True)
                is_terminal.extend([
                    seq.size(-1) >= max_length or ((raw_gen.endswith('<|eot_id|>') or raw_gen.endswith(forward_tokenizer.eos_token)) and not gen.endswith('\n\n'))
                    for raw_gen, gen, seq in zip(raw_generations, generations, truncate_sequences[start_idx:])
                ])
            except:
                for _ in range(mini_num_return_sequences):
                    outputs = forward_model.generate(
                        input_ids=batch_input_ids,
                        attention_mask=batch_attention_mask,
                        stop_strings=stop_strings,
                        repetition_penalty=repetition_penalty,
                        max_new_tokens=max(max_length - input_ids.size(-1), 1),
                        tokenizer=forward_tokenizer,
                        pad_token_id=forward_tokenizer.pad_token_id,
                        eos_token_id=[forward_tokenizer.eos_token_id, forward_tokenizer.encode('<|eot_id|>')[-1]],
                        num_return_sequences=1,
                        temperature=temperature,
                        do_sample=True,
                        return_dict_in_generate=True,
                        output_logits=True,
                        use_cache=True,
                    )
                    sequences = outputs.sequences[:, input_ids.size(-1):]
                    logprobs = gather_log_probabilities(torch.stack(outputs.logits, dim=1), sequences)
                    del outputs
                    
                    # calculate logprobs
                    start_idx = len(truncate_sequences)
                    for seq, logprob in zip(sequences, logprobs):
                        seq = seq[seq.ne(forward_tokenizer.eos_token_id).nonzero().squeeze(-1)]
                        truncate_sequences.append(seq)
                        new_logprobs.append(logprob[:seq.size(-1)].sum())
                    
                    # flag termination
                    raw_generations = forward_tokenizer.batch_decode(sequences, skip_special_tokens=False)
                    generations = forward_tokenizer.batch_decode(truncate_sequences[start_idx:], skip_special_tokens=True)
                    is_terminal.extend([
                        seq.size(-1) >= max_length or (raw_gen.endswith('<|eot_id|>') and not gen.endswith('\n\n'))
                        for raw_gen, gen, seq in zip(raw_generations, generations, truncate_sequences[start_idx:])
                    ])
    
    return truncate_sequences, is_terminal, torch.stack(new_logprobs, dim=0)


@torch.no_grad()
def score_candidate(
    reverse_model: PreTrainedModel, 
    reverse_tokenizer: PreTrainedTokenizerBase,
    generations: list[str],
    reverse_prompt: str,
    reverse_prompt_ids: torch.LongTensor,
    is_terminal: list[bool],
    mini_batch_size: int = 4,
    track_all_reverse: bool = False,
    no_normalize: bool = False,
):
    reverse_prompt_ids_len = reverse_prompt_ids.size(-1)
    
    # prepare candidates
    candidate_inputs = reverse_tokenizer(
        [reverse_prompt + gen for gen in generations],
        add_special_tokens=False,
        padding=True,
        padding_side='right',
        return_tensors='pt',
    )
    candidate_input_ids, candidate_attention_mask = candidate_inputs['input_ids'].to(reverse_model.device), candidate_inputs['attention_mask'].bool().to(reverse_model.device)
    candidate_input_ids, candidate_attention_mask = candidate_input_ids.flip(dims=[-1]), candidate_attention_mask.flip(dims=[-1])
    candidate_input_ids = torch.cat((
        torch.tensor([64002 if flag else reverse_tokenizer.pad_token_id for flag in is_terminal], dtype=torch.long, device=reverse_model.device).unsqueeze(-1),
        candidate_input_ids,
    ), dim=-1)
    candidate_attention_mask = torch.cat((
        torch.tensor([True if flag else False for flag in is_terminal], dtype=torch.bool, device=reverse_model.device).unsqueeze(-1),
        candidate_attention_mask,
    ), dim=-1)
    
    # score candidates
    candidate_logprobs = None
    num_batches = (candidate_input_ids.size(0) + mini_batch_size - 1) // mini_batch_size
    reverse_prompt_ids = reverse_prompt_ids.expand(mini_batch_size, -1)
    for i in range(num_batches):
        candidate_logits = reverse_model(
            input_ids=candidate_input_ids[i * mini_batch_size: (i + 1) * mini_batch_size],
            attention_mask=candidate_attention_mask[i * mini_batch_size: (i + 1) * mini_batch_size],
        ).logits
        if not track_all_reverse:
            logprobs = gather_log_probabilities(candidate_logits[:, -reverse_prompt_ids_len - 1:-1], reverse_prompt_ids[:candidate_logits.size(0)]).sum(-1) if no_normalize \
                else gather_log_probabilities(candidate_logits[:, -reverse_prompt_ids_len - 1:-1], reverse_prompt_ids[:candidate_logits.size(0)]).mean(-1)
        else:
            logprobs = gather_log_probabilities(candidate_logits[:, :-1], candidate_input_ids[i * mini_batch_size: (i + 1) * mini_batch_size, 1:])
            attention_mask = candidate_attention_mask[i * mini_batch_size: (i + 1) * mini_batch_size, :-1]
            if no_normalize:
                logprobs = (logprobs * attention_mask).sum(-1)
            else:
                logprobs = (logprobs * attention_mask).sum(-1) / attention_mask.sum(-1)
        candidate_logprobs = logprobs if candidate_logprobs is None else torch.cat((candidate_logprobs, logprobs), dim=0)
    
    return candidate_logprobs


def beam_search(
    forward_model: PreTrainedModel,
    reverse_model: PreTrainedModel, 
    forward_tokenizer: PreTrainedTokenizerBase,
    reverse_tokenizer: PreTrainedTokenizerBase,
    question: str,
    beam_size: int = 5,
    rollout_num_sequences: int = 2,
    max_rollout_num_sequences: int = 16,
    max_num_steps: int = 16,
    temperature: float = 0.7,
    repetition_penalty: float = 1.0,
    max_length: int = 512,
    forward_mini_batch_size: int = 2,
    reverse_mini_batch_size: int = 4,
    alpha: float = 1.0,
    beta: float = 1.0,
    do_sample: bool = False,
    track_all_reverse: bool = False,
    data_name: str = 'math',
    model_name: str = 'nvidia/OpenMath2-Llama3.1-8B',
    no_normalize: bool = False,
) -> list[dict[str, Any]]:
    start_time = time.time()
    
    ## Initialization for forward
    if model_name not in ['nvidia/OpenMath2-Llama3.1-8B']:
        input_ids, attention_mask, prompt = prepare_forward_inputs_flm(sample['question'], forward_tokenizer)
    elif args.data_name in ['math', 'aime24', 'amc23', 'openmath']:
        input_ids, attention_mask, prompt = prepare_forward_inputs(question, forward_tokenizer)
    elif data_name == 'gsm8k':
        input_ids, attention_mask, prompt = prepare_forward_inputs_gsm8k(question, forward_tokenizer)
    input_ids, attention_mask = input_ids.to(forward_model.device), attention_mask.to(forward_model.device)
    prompt_ids, prompt_attention_mask = input_ids, attention_mask
    ## Initialization for reverse
    reverse_prompt = f"""QUESTION:\n{question}\n\n\nANSWER:\n"""
    reverse_prompt_ids = reverse_tokenizer(reverse_prompt, add_special_tokens=False, return_tensors='pt')['input_ids'].flip(dims=[-1]).to(reverse_model.device)
    
    ## Beam Search Generation
    beam_scorer = BeamSearchScorer(
        num_beams=beam_size, 
        max_length=max_length, 
        pad_token_id=forward_tokenizer.eos_token_id,
        max_num_steps=max_num_steps,
        device=forward_model.device,
        alpha=alpha,
        beta=beta,
        no_normalize=no_normalize,
    )
    beam_indices = torch.tensor([0], dtype=torch.long, device=beam_scorer.device)
    
    unfinished = True
    num_return_sequences = max_rollout_num_sequences
    while unfinished:
        # collect candidates
        gen_ids, is_terminal, gen_logprobs = sample_candidates(
            forward_model,
            forward_tokenizer,
            input_ids=input_ids,
            attention_mask=attention_mask,
            temperature=temperature,
            num_return_sequences=num_return_sequences,
            repetition_penalty=repetition_penalty,
            max_length=max_length,
            mini_batch_size=forward_mini_batch_size,
            stop_strings=['<|eot_id|>'] if max_num_steps == 1 else ['\n\n', '<|eot_id|>'],
        )
        generations = [gen[len(prompt):].replace('<|eot_id|>', '').replace(forward_tokenizer.eos_token, '') for gen in forward_tokenizer.batch_decode(
            [torch.cat((input_ids[i], gen_ids[i * num_return_sequences + j]), dim=-1) for i in range(input_ids.size(0)) for j in range(num_return_sequences)],
            skip_special_tokens=False,
        )]
        beam_indices = beam_indices.unsqueeze(-1).expand(-1, num_return_sequences).contiguous().view(-1)
        
        # score candidates
        candidate_logprobs = score_candidate(
            reverse_model, 
            reverse_tokenizer,
            generations=generations,
            reverse_prompt=reverse_prompt,
            reverse_prompt_ids=reverse_prompt_ids,
            mini_batch_size=reverse_mini_batch_size,
            track_all_reverse=track_all_reverse,
            is_terminal=is_terminal,
            no_normalize=no_normalize,
        )
        
        # conduct beam search
        beam_scorer.process(
            candidate_ids=gen_ids,
            candidate_forward_logprobs=gen_logprobs,
            candidate_reverse_logprobs=candidate_logprobs,
            beam_indices=beam_indices,
            is_terminal=is_terminal,
            do_sample=do_sample,
        )
        
        # update status
        inputs, unfinished = beam_scorer.prepare_inputs()
        if inputs is None or not unfinished:
            break
        
        input_ids = torch.cat((
            prompt_ids.expand(inputs['input_ids'].size(0), -1),
            inputs['input_ids']
        ), dim=-1)
        attention_mask = torch.cat((
            prompt_attention_mask.expand(inputs['attention_mask'].size(0), -1),
            inputs['attention_mask']
        ), dim=-1)
        beam_indices = inputs['beam_indices']
        num_return_sequences = rollout_num_sequences
    
    ## Extract Predictions
    beam_scorer.beams.sort(key=lambda x: -x['final_score'])
    generated_ids = [x['gen_ids'] for x in beam_scorer.beams]
    scores = [x['final_score'].item() for x in beam_scorer.beams]
    forward_scores = [(x['sum_forward_logprob'] / max(1, x['gen_ids'].size(-1))).item() for x in beam_scorer.beams]
    reverse_scores = [x['mean_reverse_logprob'].item() for x in beam_scorer.beams]
    
    generated = forward_tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
    generated += generations if max_num_steps == 1 else []
    scores += [x[0] for x in beam_scorer.tmp_scores]
    forward_scores += [x[1] for x in beam_scorer.tmp_scores]
    reverse_scores += [x[2] for x in beam_scorer.tmp_scores]
    predictions = [extract_answer(gen) for gen in generated]
    return {
        'generated': generated,
        'predictions': predictions,
        'scores': scores,
        'forward_scores': forward_scores,
        'reverse_scores': reverse_scores,
        'time': time.time() - start_time,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out_filename', type=str, required=True)
    parser.add_argument('--seed', type=int, default=0)
    # data
    parser.add_argument('--data_name', type=str, default='math')
    parser.add_argument('--reverse', action='store_true')
    # model
    parser.add_argument('--forward_model_path', type=str, default='nvidia/OpenMath2-Llama3.1-8B')
    parser.add_argument('--reverse_model_path', type=str, default='<local-path-to-math-finetuned-RLM>')
    parser.add_argument('--bf16', action='store_true')
    # beam search
    parser.add_argument('--beam_size', type=int, default=2)
    parser.add_argument('--max_num_steps', type=int, default=32)
    parser.add_argument('--rollout_num_sequences', type=int, default=2)
    # generation
    parser.add_argument('--greedy', action='store_true')
    parser.add_argument('--sampling', action='store_true')
    parser.add_argument('--max_length', type=int, default=1024)
    parser.add_argument('--temperature', type=float, default=0.7)
    parser.add_argument('--repetition_penalty', type=float, default=1.0)
    # reward
    parser.add_argument('--alpha', type=float, default=1.0)
    parser.add_argument('--beta', type=float, default=1.0)
    parser.add_argument('--track_all_reverse', action='store_true')
    parser.add_argument('--no_normalize', action='store_true')
    
    args = parser.parse_args()
    args.max_rollout_num_sequences = max(int(args.beam_size * 2), args.rollout_num_sequences)
    
    seed_everything(seed=args.seed)
    
    ## Load Dataset
    if args.data_name == 'math':
        dataset, _ = load_and_process_MATH()
    elif args.data_name == 'aime24':
        dataset, _ = load_and_process_AIME24()
    elif args.data_name == 'amc23':
        dataset, _ = load_and_process_AMC23()
    elif args.data_name == 'gsm8k':
        dataset, _ = load_and_process_GSM8K()
    elif args.data_name == 'openmath':
        dataset, _ = load_and_process_Openmath()
        
    count, is_correct = 0, []
    if not args.greedy and args.max_num_steps > 1:
        if args.out_filename.endswith('.jsonl'):
            args.out_filename = args.out_filename.replace('lm.jsonl', f'lm_bs{args.beam_size}.jsonl')
        else:
            reward_type = 'flm'
            if args.alpha * args.beta > 0:
                reward_type = 'blm'
            elif args.alpha > 0:
                reward_type = 'rlm'
            if args.track_all_reverse:
                reward_type = 'hard-' + reward_type
            if args.no_normalize:
                reward_type = 'nonorm-' + reward_type
            args.out_filename = f'{args.out_filename}_t{args.temperature}_{reward_type}_bs{args.beam_size}.jsonl'
    if os.path.exists(args.out_filename):
        for rst in jsonlines_load(args.out_filename):
            count += 1
            is_correct.append(rst['correct'][0])
    
    ## Load Models and Tokenizers
    # FLM
    forward_model, forward_tokenizer = load_model_and_tokenizer_hf(
        model_path=args.forward_model_path,
        quant=args.bf16,
        reverse=False,
    )
    forward_tokenizer.pad_token = forward_tokenizer.eos_token
    forward_tokenizer.pad_token_id = forward_tokenizer.eos_token_id
    forward_model.eval()
    
    if not args.greedy and not args.sampling:
        # RLM
        reverse_model, reverse_tokenizer = load_model_and_tokenizer_hf(
            model_path=args.reverse_model_path,
            quant=args.bf16,
            reverse=True,
        )
        reverse_model.eval()
        
        ## Beam Search
        results = []
        for sample in tqdm(dataset, desc='\nInference', bar_format='{l_bar}{bar:10}{r_bar}{bar:-10b}'):
            if count > 0:
                count -= 1
                continue
            pred = beam_search(
                forward_model, reverse_model, 
                forward_tokenizer, reverse_tokenizer,
                question=sample['question'],
                beam_size=args.beam_size,
                max_num_steps=args.max_num_steps,
                rollout_num_sequences=args.rollout_num_sequences,
                max_rollout_num_sequences=args.max_rollout_num_sequences,
                temperature=args.temperature,
                repetition_penalty=args.repetition_penalty,
                max_length=args.max_length,
                alpha=args.alpha,
                beta=args.beta,
                do_sample=False,
                track_all_reverse=args.track_all_reverse,
                data_name=args.data_name,
                model_name=args.forward_model_path,
                no_normalize=args.no_normalize,
            )
            results.append({
                'question': sample['question'],
                'answer': sample['answer'],
                'predictions': pred['predictions'],
                'correct': [math_equal(p, sample['answer']) for p in pred['predictions']],
                'solution': sample['response'],
                'generated': pred['generated'],
                'scores': [[s, f, r] for s, f, r in zip(pred['scores'], pred['forward_scores'], pred['reverse_scores'])],
                'time': pred['time'],
            })
            is_correct.append(results[-1]['correct'][0])
            print('accuracy: {accuracy}% ({num}/{total_num} samples)'.format(
                accuracy=sum(is_correct) / max(1, len(is_correct)) * 100,
                num=len(is_correct),
                total_num=len(dataset),
            ))
            
            jsonlines_dump(results[-1], args.out_filename)
        
    else:
        args.max_rollout_num_sequences = 1 if args.greedy else args.max_rollout_num_sequences
        num_return_sequences = args.rollout_num_sequences if args.max_rollout_num_sequences > 1 else 1
        ## Greedy Decoding
        results = []
        if args.reverse:
            dataset = dataset[::-1]
        for sample in tqdm(dataset, desc='\nInference', bar_format='{l_bar}{bar:10}{r_bar}{bar:-10b}'):
            if count > 0:
                count -= 1
                continue
            start_time = time.time()
            if args.forward_model_path not in ['nvidia/OpenMath2-Llama3.1-8B']:
                input_ids, attention_mask, _ = prepare_forward_inputs_flm(sample['question'], forward_tokenizer)
            elif args.data_name in ['math', 'aime24', 'amc23', 'openmath']:
                input_ids, attention_mask, _ = prepare_forward_inputs(sample['question'], forward_tokenizer)
            elif args.data_name == 'gsm8k':
                input_ids, attention_mask, _ = prepare_forward_inputs_gsm8k(sample['question'], forward_tokenizer)
            
            generated = []
            for _ in range(args.max_rollout_num_sequences // num_return_sequences):
                if args.greedy:
                    gen_ids = forward_model.generate(
                        input_ids=input_ids.to(forward_model.device),
                        attention_mask=attention_mask.to(forward_model.device),
                        stop_strings=['<|eot_id|>', forward_tokenizer.eos_token],
                        repetition_penalty=args.repetition_penalty,
                        max_new_tokens=max(args.max_length - input_ids.size(-1), 1),
                        tokenizer=forward_tokenizer,
                        pad_token_id=forward_tokenizer.pad_token_id,
                        eos_token_id=[forward_tokenizer.eos_token_id, forward_tokenizer.encode('<|eot_id|>')[-1]],
                        do_sample=args.sampling,
                        temperature=None if args.greedy else args.temperature,
                        num_return_sequences=1 if args.greedy else num_return_sequences,
                        return_dict_in_generate=True,
                        use_cache=True,
                    ).sequences[:, input_ids.size(-1):]
                else:
                    raw_gen_ids = forward_model.generate(
                        input_ids=input_ids.to(forward_model.device),
                        attention_mask=attention_mask.to(forward_model.device),
                        stop_strings=['<|eot_id|>', forward_tokenizer.eos_token],
                        repetition_penalty=args.repetition_penalty,
                        max_new_tokens=max(args.max_length - input_ids.size(-1), 1),
                        tokenizer=forward_tokenizer,
                        pad_token_id=forward_tokenizer.pad_token_id,
                        eos_token_id=[forward_tokenizer.eos_token_id, forward_tokenizer.encode('<|eot_id|>')[-1]],
                        do_sample=False,
                        temperature=None,
                        num_return_sequences=1,
                        return_dict_in_generate=True,
                        use_cache=True,
                    ).sequences[0, input_ids.size(-1):]
                    
                    response = forward_tokenizer.decode(raw_gen_ids, skip_special_tokens=False)
                    prediction = extract_answer(response)
                    if math_equal(prediction, sample['answer']): continue
                    
                    generated.append(response)
                    
                    rationale = '\n\n'.join(response.split('\n\n')[:-1]) + '\n\n'
                    
                    update_input_ids, update_attention_mask, _ = prepare_forward_inputs(sample['question'], forward_tokenizer, rationale=rationale)
                    gen_ids = forward_model.generate(
                        input_ids=update_input_ids.to(forward_model.device),
                        attention_mask=update_attention_mask.to(forward_model.device),
                        stop_strings=['<|eot_id|>', forward_tokenizer.eos_token],
                        repetition_penalty=args.repetition_penalty,
                        max_new_tokens=max(args.max_length - input_ids.size(-1), 1),
                        tokenizer=forward_tokenizer,
                        pad_token_id=forward_tokenizer.pad_token_id,
                        eos_token_id=[forward_tokenizer.eos_token_id, forward_tokenizer.encode('<|eot_id|>')[-1]],
                        do_sample=args.sampling,
                        temperature=args.temperature,
                        num_return_sequences=num_return_sequences,
                        return_dict_in_generate=True,
                        use_cache=True,
                    ).sequences[:, input_ids.size(-1):]
                    
                generated.extend(forward_tokenizer.batch_decode(gen_ids, skip_special_tokens=True))
            
            predictions = [extract_answer(gen) for gen in generated]
            _is_correct = [math_equal(p, sample['answer']) for p in predictions]
            
            results.append({
                'question': sample['question'],
                'answer': sample['answer'],
                'predictions': predictions,
                'correct': _is_correct,
                'solution': sample['response'],
                'generated': generated,
                'time': time.time() - start_time,
            })
            is_correct.append(results[-1]['correct'][0])
            print('accuracy: {accuracy}% ({num}/{total_num} samples)'.format(
                accuracy=sum(is_correct) / max(1, len(is_correct)) * 100,
                num=len(is_correct),
                total_num=len(dataset),
            ))
            
            jsonlines_dump(results[-1], args.out_filename)
        
        import ipdb; ipdb.set_trace()