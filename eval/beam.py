import torch
import torch.nn.functional as F


class BeamHypothesis:
    def __init__(self, tokens, log_prob):
        self.tokens = tokens
        self.log_prob = log_prob

    def avg_log_prob(self, alpha=0.6, length_penalty=None):
        lp = length_penalty if length_penalty else self._length_penalty(alpha)
        return self.log_prob / lp

    def _length_penalty(self, alpha):
        len_t = len(self.tokens)
        return ((5 + len_t) ** alpha) / ((5 + 1) ** alpha)


class BeamSearch:
    def __init__(self, model, beam_size=4, alpha=0.6, max_len=50):
        self.model = model
        self.beam_size = beam_size
        self.alpha = alpha
        self.max_len = max_len

    def search(self, src, src_mask, sos_idx=1, eos_idx=2):
        encoder_out = self.model.encode(src, src_mask)
        init_tokens = torch.tensor([[sos_idx]], device=src.device)
        hyps = [BeamHypothesis([sos_idx], 0.0)]
        for _ in range(self.max_len):
            new_hyps = []
            for hyp in hyps:
                if hyp.tokens[-1] == eos_idx:
                    new_hyps.append(hyp)
                    continue
                tgt = torch.tensor([hyp.tokens], device=src.device)
                tgt_mask = torch.tril(torch.ones(1, len(hyp.tokens), len(hyp.tokens))).bool().to(src.device)
                out = self.model.decode(encoder_out, src_mask, tgt, tgt_mask)
                logits = self.model.generator(out[:, -1])
                log_probs = F.log_softmax(logits, dim=-1)
                topk_probs, topk_idx = log_probs.topk(self.beam_size)
                for i in range(self.beam_size):
                    new_tokens = hyp.tokens + [topk_idx[0, i].item()]
                    new_prob = hyp.log_prob + topk_probs[0, i].item()
                    new_hyps.append(BeamHypothesis(new_tokens, new_prob))
            hyps = sorted(new_hyps, key=lambda h: h.avg_log_prob(self.alpha), reverse=True)[:self.beam_size]
            if all(h.tokens[-1] == eos_idx for h in hyps):
                break
        best = max(hyps, key=lambda h: h.avg_log_prob(self.alpha))
        return best.tokens


def length_penalty(len_t, alpha=0.6):
    return ((5 + len_t) ** alpha) / ((5 + 1) ** alpha)
