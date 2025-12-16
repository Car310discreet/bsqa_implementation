import torch

print("PyTorch Version:", torch.__version__)
print("CUDA Available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    print(f"Memory Usage: {torch.cuda.memory_allocated()/1024**2:.2f} MB")

    x = torch.rand(5, 3).cuda()
    print("Test Tensor on GPU:\n", x)
else:
    print("ERROR: Running on CPU")