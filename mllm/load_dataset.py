from datasets import load_from_disk

ds = load_from_disk("/home/npalghat/EasyR1/mllm/sharegpt4v_rl_full")

print(ds)
print(ds["train"][0])
