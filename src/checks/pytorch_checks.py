import torch

acc = torch.accelerator.current_accelerator()
device = acc.type if acc is not None else "cpu"

print(f"using {device} device")

print(torch.__version__, torch.version.cuda, torch.cuda.is_available())
