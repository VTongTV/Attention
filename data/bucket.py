def bucket_by_length(pairs, bucket_size=10):
    buckets = {}
    for src, tgt in pairs:
        key = (len(src.split()) // bucket_size, len(tgt.split()) // bucket_size)
        buckets.setdefault(key, []).append((src, tgt))
    return list(buckets.values())
