import torch, torchvision as tv, coremltools as ct
m = tv.models.mobilenet_v3_large(weights="IMAGENET1K_V1").eval()
ex = torch.randn(1,3,224,224)
ts = torch.jit.trace(m, ex)
ml = ct.convert(ts, inputs=[ct.ImageType(shape=ex.shape, scale=1/255.0)], 
                minimum_deployment_target=ct.target.iOS15)
ml.save("models/MobileNet-v3-Large.mlpackage")
