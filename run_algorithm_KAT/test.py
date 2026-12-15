import torch
print(torch.version.cuda)
print(torch.cuda.is_available())

# 打印cuDNN版本
print("cuDNN version:", torch.backends.cudnn.version())


import torch

# Ensure a tensor is on GPU
x = torch.randn(64, 1, 28, 28, device='cuda')  # Example size and batch for testing

try:
    # Apply FFT2
    y = torch.fft.fft2(x)
    print("FFT successful, output shape:", y.shape)
except Exception as e:
    print("Error occurred:", e)

