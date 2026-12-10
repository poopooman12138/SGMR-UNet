import torch

ckpt_path = r"D:\pythoncase\cervical_PTV\checkpoints\unetr_best_model.pth"

ckpt = torch.load(ckpt_path, map_location="cpu")

# 兼容不同保存方式
if isinstance(ckpt, dict):
    if "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    elif "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    elif "model" in ckpt:
        state_dict = ckpt["model"]
    else:
        state_dict = ckpt
else:
    state_dict = ckpt

# 去掉 module.
new_state_dict = {}
for k, v in state_dict.items():
    if k.startswith("module."):
        k = k.replace("module.", "", 1)
    new_state_dict[k] = v

print("=" * 100)
print("checkpoint 中前 50 个参数:")
print("=" * 100)

for i, (k, v) in enumerate(new_state_dict.items()):
    print(f"{i:03d} | {k:60s} | {tuple(v.shape)}")
    if i >= 50:
        break

print("\n")
print("=" * 100)
print("疑似 UNETR feature_size / base_channels 的参数:")
print("=" * 100)

for k, v in new_state_dict.items():
    if v.ndim == 5:
        # Conv3d 权重一般是 [out_channels, in_channels, kD, kH, kW]
        if v.shape[1] == 1:
            print(f"{k:60s} | shape={tuple(v.shape)} | 可能 base_channels={v.shape[0]}")