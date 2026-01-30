import sys
print("python:", sys.version)

try:
    import torch
    print("torch:", torch.__version__)
except Exception as e:
    print("torch: not installed")
