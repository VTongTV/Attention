from dataclasses import dataclass


@dataclass
class EvalConfig:
    beam_size: int = 4
    alpha: float = 0.6
    max_len_offset: int = 50

    def parsing(self):
        return EvalConfig(beam_size=21, alpha=0.3, max_len_offset=300)
