import torch, torch.nn as nn, torch.nn.functional as F
import segmentation_models_pytorch as smp
import timm

NUM_CLASSES = 4
DINO_NAME = "vit_base_patch14_dinov2.lvd142m"
DINO3_NAME = "vit_base_patch16_dinov3.lvd1689m"  # 패치 16, 448 입력에서 28x28 격자
BLOCKS = (2, 5, 8, 11)  # 3,6,9,12번째 블록


def up_block(cin, cout):
    return nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                         nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.GroupNorm(32, cout), nn.GELU())


class DinoSeg(nn.Module):
    def __init__(self, img_size=448, pretrained=True, name=DINO_NAME):
        super().__init__()
        self.backbone = timm.create_model(name, pretrained=pretrained, img_size=img_size, num_classes=0)
        d = self.backbone.embed_dim
        self.fuse = nn.Conv2d(d * len(BLOCKS), 256, 1)
        self.up = nn.Sequential(up_block(256, 256), up_block(256, 256))
        self.head = nn.Conv2d(256, NUM_CLASSES, 1)

    def forward(self, x):
        feats = self.backbone.forward_intermediates(x, indices=list(BLOCKS), norm=False, output_fmt="NCHW",
                                                    intermediates_only=True)
        y = self.head(self.up(self.fuse(torch.cat(feats, 1))))
        return F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)


def build_model(name):
    if name == "unet_r34":
        return smp.Unet("resnet34", encoder_weights="imagenet", classes=NUM_CLASSES)
    if name == "dinov2_b":
        return DinoSeg()
    if name == "dinov3_b":
        return DinoSeg(name=DINO3_NAME)
    raise ValueError(name)


def param_groups(model, name):
    if name == "unet_r34":
        return [{"params": model.parameters(), "lr": 3e-4}]
    bb = list(model.backbone.parameters())
    ids = {id(p) for p in bb}
    return [{"params": bb, "lr": 2e-5}, {"params": [p for p in model.parameters() if id(p) not in ids], "lr": 2e-4}]
