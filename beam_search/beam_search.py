import torch

from utils import right_padding, left_padding


class BeamSearchScorer:
    def __init__(
        self,
        num_beams: int,
        max_length: int,
        pad_token_id: int,
        device: torch.device,
        alpha: float = 1.0,
        beta: float = 1.0,
        max_num_steps: int = 32,
        no_normalize: bool = False,
    ):
        self.beam_size = num_beams
        self.max_length = max_length
        self.pad_token_id = pad_token_id
        self.alpha = alpha
        self.beta = beta
        self.max_num_steps = max_num_steps
        self.normalize = not no_normalize
        self.device = device
        
        self.beams = []
        self.beams.append({
            'gen_ids': torch.tensor([], dtype=torch.long).to(device),
            'sum_forward_logprob': torch.tensor(0.0).to(device),
            'mean_reverse_logprob': None,
            'score': None,
            'final_score': None,
            'is_terminal': False,
            'num_steps': 0,
        })
        
        self.hyps = []
        '''
        beam_index: int
        score: torch.FloatTensor
        '''
        
        self.tmp_scores = []
    
    def __len__(self):
        return len(self.beams)

    def prepare_inputs(self):
        input_ids, attention_mask, terminate_flags, beam_indices = [], [], [], []
        for i, x in enumerate(self.beams):
            if x['is_terminal']:
                terminate_flags.append(True)
                continue
            terminate_flags.append(False)
            input_ids.append(x['gen_ids'])
            attention_mask.append(x['gen_ids'].new_ones(x['gen_ids'].size(), dtype=torch.bool))
            beam_indices.append(i)

        return {
            'input_ids': left_padding(input_ids, padding_value=self.pad_token_id),
            'attention_mask': left_padding(attention_mask, padding_value=False),
            'beam_indices': torch.tensor(beam_indices, dtype=torch.long, device=self.device),
        } if len(input_ids) else None, not all(terminate_flags)
    
    def process(
        self,
        candidate_ids: list[torch.LongTensor],
        candidate_forward_logprobs: torch.FloatTensor,
        candidate_reverse_logprobs: torch.FloatTensor,
        beam_indices: torch.LongTensor,
        is_terminal: list[bool],
        do_sample: bool = False,
    ):
        forward_scores = torch.stack([self.beams[i]['sum_forward_logprob'] for i in beam_indices], dim=0) + candidate_forward_logprobs
        if self.normalize:
            forward_scores /= torch.tensor([self.beams[i]['gen_ids'].size(-1) + gen_ids.size(-1) for i, gen_ids in zip(beam_indices, candidate_ids)], device=self.device)
        candidate_scores = self.beta * forward_scores + self.alpha * candidate_reverse_logprobs
        self.tmp_scores = [[(f + r).item(), f.item(), r.item()] for f, r in zip(forward_scores, candidate_reverse_logprobs)]
        if len(self.hyps):
            candidate_scores = torch.cat((candidate_scores, torch.stack([x['score'] for x in self.hyps], dim=0)), dim=-1)
        
        ## Pick candidates
        if do_sample:
            probs = F.softmax(candidate_scores, dim=-1)
            selected_indexes = torch.multinomial(probs, num_samples=self.beam_size)
            selected_scores = candidate_scores[selected_indexes]
        else:
            selected_scores, selected_indexes = torch.topk(candidate_scores, self.beam_size, largest=True, sorted=True)
        
        ## Update beams
        new_beams = []
        for index, cur_score in zip(selected_indexes, selected_scores):
            if index >= len(candidate_ids):
                beam_index = self.hyps[index - len(candidate_ids)]['beam_index']
                new_beams.append(self.beams[beam_index])
                continue
            beam_index, is_terminal_flag = beam_indices[index], is_terminal[index]
            is_terminal_flag = is_terminal_flag or self.beams[beam_index]['num_steps'] + 1 >= self.max_num_steps
            new_beams.append({
                'gen_ids': torch.cat((self.beams[beam_index]['gen_ids'], candidate_ids[index]), dim=-1),
                'sum_forward_logprob': self.beams[beam_index]['sum_forward_logprob'] + candidate_forward_logprobs[index],
                'mean_reverse_logprob': candidate_reverse_logprobs[index],
                'score': cur_score,
                'final_score': cur_score if is_terminal_flag else None,
                'is_terminal': is_terminal_flag,
                'num_steps': self.beams[beam_index]['num_steps'] + 1,
            })
        self.beams = new_beams
        
        ## Update hyps
        self.hyps = [{
            'beam_index': i,
            'score': x['score'],
        } for i, x in enumerate(self.beams) if x['is_terminal']]

