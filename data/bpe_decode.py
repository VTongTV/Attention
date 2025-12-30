def bpe_decode(tokens):
    text = "".join(tokens)
    return text.replace("</w>", " ").strip()
