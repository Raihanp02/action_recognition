import torch

print(torch.__version__)
print(torch.cuda.is_available())


model = torch.hub.load(
    "facebookresearch/pytorchvideo",  # repository
    "slowfast_r50",                   # model name
    pretrained=True                   # load Kinetics-400 pretrained weights
)

model = model.eval().cuda()