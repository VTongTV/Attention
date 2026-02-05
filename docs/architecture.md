# architecture

## model

the transformer follows vaswani et al. (2017), arxiv:1706.03762v7.

### encoder

N=6 identical layers. each layer has:
1. multi-head self-attention (h=8, d_k=d_v=64)
2. position-wise FFN (d_model=512 -> d_ff=2048 -> d_model=512)
3. residual connection + layer normalization after each sublayer

### decoder

N=6 identical layers. each layer has:
1. masked multi-head self-attention (causal mask prevents future positions)
2. multi-head cross-attention (queries from decoder, keys/values from encoder)
3. position-wise FFN
4. residual connection + layer normalization after each sublayer

### embeddings

- token embedding: multiply by sqrt(d_model)
- positional encoding: sinusoidal PE(pos,2i)=sin(pos/10000^(2i/d_model))
- weight sharing: encoder embed = decoder embed = pre-softmax projection

### attention

Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) V

multi-head: Concat(head_1,...,head_h) W^O

### big model

d_model=1024, h=16, d_ff=4096, P_drop=0.3 (0.1 for en-fr), ~213M params
