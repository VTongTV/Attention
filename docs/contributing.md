# contributing

## code style

- smallest, simplest code. let it fail.
- no try/except unless the paper specifies a numeric boundary.
- no type hints. no abstract base classes. no factories.
- docstrings: one or two sentences max. try to avoid them.
- no comments. the code is the comment. exception: `# eq 1` or `# section 3.4`.
- imports: stdlib, then torch, then local. one per line.
- variable names match the paper: d_model, d_ff, d_k, d_v, h, N, P_drop, eps_ls.

## language

- lowercase, informal, concise. no filler.
- commit messages: one short paragraph. lowercase. no period.
- no "we", "our", "note that", "simply", "just", "easily".
- one word = one meaning. pick "loss" not "cost". pick "mask" not "attention_mask".

## git

- all commits to main. no branches. no merges.
- one logical change per commit.
- commit message format: `<scope>: <what changed>`.
- scope: init, config, data, model, train, eval, experiment, ablation, parsing, viz, baseline, test, docs.

## testing

- pytest. one test file per module.
- test what the paper specifies: output shapes, constant values, masking correctness.
- do not test pytorch internals.
