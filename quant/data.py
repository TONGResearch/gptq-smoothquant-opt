import random

from datasets import load_dataset
from huggingface_hub import hf_hub_download


def wikitext2_ids(tokenizer, split="test"):
    # GPTQ appendix says "validation set", but the released datautils.py loads split='test'.
    # Keep it switchable so both can be checked.
    # "wikitext" moved to "Salesforce/wikitext" on the hub; same files.
    data = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    return tokenizer("\n\n".join(data["text"]), return_tensors="pt").input_ids


def c4_calib(tokenizer, nsamples=128, seqlen=2048, seed=0):
    # Same sampling loop as IST-DASLab/gptq datautils.get_c4, so seed 0 should pick the same windows.
    # Fetch the one shard as a file and read it as plain json: same rows in the same order as
    # load_dataset("allenai/c4", data_files=...), but it also works with HF_HUB_OFFLINE=1.
    shard = hf_hub_download("allenai/c4", "en/c4-train.00000-of-01024.json.gz", repo_type="dataset")
    data = load_dataset("json", data_files=shard, split="train")
    random.seed(seed)
    samples = []
    for _ in range(nsamples):
        while True:
            i = random.randint(0, len(data) - 1)
            ids = tokenizer(data[i]["text"], return_tensors="pt").input_ids
            if ids.shape[1] >= seqlen:
                break
        # a text of exactly seqlen tokens makes the reference call randint(0, -1) and crash;
        # take its only valid window instead. Other cases draw exactly as the reference does.
        start = 0
        if ids.shape[1] > seqlen:
            start = random.randint(0, ids.shape[1] - seqlen - 1)
        samples.append(ids[:, start:start + seqlen])
    return samples


def pile_calib(tokenizer, nsamples=512, seqlen=512, seed=42):
    # SmoothQuant's generate_act_scales.py: shuffle pile val with seed 42, take the first n texts,
    # truncate to seqlen (so samples have different lengths).
    # Read the single file as json, as SmoothQuant's own calibration code does; works offline.
    shard = hf_hub_download("mit-han-lab/pile-val-backup", "val.jsonl.zst", repo_type="dataset")
    data = load_dataset("json", data_files=shard, split="train")
    data = data.shuffle(seed=seed)
    return [
        tokenizer(data[i]["text"], return_tensors="pt", max_length=seqlen, truncation=True).input_ids
        for i in range(nsamples)
    ]
