"""Hybrid CNN-Transformer for microorganism classification.

The CNN reads local texture -- stain uptake, cell wall morphology, granularity --
which is what actually separates one species from another under a microscope.
The transformer then reasons over the whole field of view, so a decision can
account for how organisms are distributed and clustered rather than judging a
single patch in isolation.

Every architectural choice below is constrained by the requirement that the
result quantizes cleanly to INT8 for deployment on modest hardware.
"""

import torch
import torch.nn as nn
import timm


class DropPath(nn.Module):
    """Stochastic depth: drop a whole residual branch, per sample.

    Ordinary dropout zeroes individual activations; this zeroes an entire
    block's contribution for a given image, so the network is trained as an
    ensemble of shallower networks. It is the regulariser that matters most for
    a transformer trained from scratch on a few thousand images, which is
    exactly this model's situation.

    Identity at eval, so it costs nothing at inference and disappears from the
    exported ONNX graph -- it cannot affect quantization.
    """

    def __init__(self, p=0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if self.p == 0.0 or not self.training:
            return x
        keep = 1.0 - self.p
        # One Bernoulli draw per sample, broadcast over the remaining dims.
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        # Rescale so the expected activation is unchanged and eval needs no
        # compensating factor.
        return x * mask / keep


class TransformerBlock(nn.Module):
    """Pre-norm transformer encoder block.

    Pre-norm (rather than the post-norm of the original Transformer) is a
    quantization decision: post-norm lets residual activations grow to
    magnitudes that blow out an INT8 activation scale, and the accuracy loss
    shows up only after quantization, when it is expensive to diagnose.
    """

    def __init__(self, dim, num_heads, mlp_ratio=4.0, dropout=0.1, drop_path=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True,
        )
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )
        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop_path(attn_out)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class HybridCNNTransformer(nn.Module):
    """EfficientNet feature extractor followed by a transformer encoder.

    Roughly 7M parameters -- about 28 MB in FP32, about 7 MB once quantized to
    INT8, which is what makes it deployable on a small GPU or plain CPU.
    """

    def __init__(self, num_classes, img_size=224, backbone='efficientnet_b0',
                 pretrained=True, out_index=3, embed_dim=256, depth=4,
                 num_heads=8, mlp_ratio=4.0, dropout=0.1, drop_path=0.0):
        super().__init__()
        self.num_classes = num_classes
        self.img_size = img_size
        self.embed_dim = embed_dim

        # features_only with a single out_index gives the stage-3 feature map:
        # stride 16, so 14x14 tokens at 224px. Stride 32 would give 7x7, which
        # is too coarse to resolve individual bacterial cells.
        self.backbone = timm.create_model(
            backbone,
            pretrained=pretrained,
            features_only=True,
            out_indices=(out_index,),
        )
        self._truncate_backbone(out_index)
        backbone_channels = self.backbone.feature_info.channels()[-1]
        reduction = self.backbone.feature_info.reduction()[-1]

        grid = img_size // reduction
        self.grid_size = grid
        num_patches = grid * grid

        # 1x1 conv projects CNN channels to the transformer width.
        self.proj = nn.Conv2d(backbone_channels, embed_dim, kernel_size=1)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(dropout)

        # Linearly increasing drop rate with depth, the standard schedule: early
        # blocks build features every later block depends on, so dropping them
        # is more damaging than dropping the last one.
        drop_path_rates = [
            drop_path * i / max(depth - 1, 1) for i in range(depth)
        ]
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout, dpr)
            for dpr in drop_path_rates
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.head_drop = nn.Dropout(dropout)
        self.head = nn.Linear(embed_dim, num_classes)

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init_weights)

    def _truncate_backbone(self, out_index):
        """Drop backbone stages after the one we actually read from.

        Depending on the family, timm's features_only wrapper may keep stages
        the forward pass never reaches. For efficientnet_b0 at out_index 3 it
        retains stages 5 and 6 -- 2.7M of 6.9M parameters, dead weight in the
        checkpoint, the optimiser state, and the download alike. ResNet is
        already truncated correctly, so this is a no-op there.
        """
        info = getattr(self.backbone.feature_info, 'info', None)
        if not info:
            return

        # feature_info.info lists every stage, not just the selected ones, so
        # the entry has to be matched on its index rather than taken from the
        # end -- info[-1] is always the final stage of the full network.
        selected = next((e for e in info if e.get('index') == out_index), None)
        if selected is None:
            return
        selected_module = selected.get('module', '')

        dropped = 0

        # Stage-list backbones (efficientnet, mobilenet): truncate the
        # Sequential just past the stage we read from. Note that stages are not
        # one-to-one with feature indices -- efficientnet_b0 exposes index 3 as
        # blocks.4, so stages 5 and 6 are both unused and both must go.
        blocks = getattr(self.backbone, 'blocks', None)
        if blocks is not None and selected_module.startswith('blocks.'):
            keep = int(selected_module.split('.')[1]) + 1
            if keep < len(blocks):
                dropped += sum(p.numel() for stage in blocks[keep:]
                               for p in stage.parameters())
                self.backbone.blocks = nn.Sequential(*list(blocks)[:keep])

        # Named-stage backbones (resnet and friends): drop any stage listed
        # after the selected one that is still attached.
        for entry in info:
            name = entry.get('module', '')
            if entry.get('index', -1) <= out_index or '.' in name:
                continue
            stage = getattr(self.backbone, name, None)
            if isinstance(stage, nn.Module):
                dropped += sum(p.numel() for p in stage.parameters())
                setattr(self.backbone, name, nn.Identity())

        if dropped:
            print(f'  pruned {dropped / 1e6:.2f}M unused backbone parameters')

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def freeze_backbone(self, frozen=True):
        """Freeze/unfreeze the CNN.

        The transformer is randomly initialised, so its early gradients are
        large and noisy. Letting those flow into pretrained CNN weights on the
        first steps destroys the features that made pretraining worth using.
        """
        for param in self.backbone.parameters():
            param.requires_grad = not frozen

    def param_groups(self, lr, backbone_lr_mult=0.1, weight_decay=0.01):
        """Discriminative learning rates, with decay off for norms and biases.

        Weight decay on LayerNorm gains and on the positional embedding pulls
        them toward zero, which degrades both convergence and INT8 behaviour.
        """
        backbone_decay, backbone_no_decay = [], []
        head_decay, head_no_decay = [], []

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            no_decay = param.ndim <= 1 or name in ('cls_token', 'pos_embed')
            is_backbone = name.startswith('backbone.')
            if is_backbone:
                (backbone_no_decay if no_decay else backbone_decay).append(param)
            else:
                (head_no_decay if no_decay else head_decay).append(param)

        return [
            {'params': backbone_decay, 'lr': lr * backbone_lr_mult,
             'weight_decay': weight_decay},
            {'params': backbone_no_decay, 'lr': lr * backbone_lr_mult,
             'weight_decay': 0.0},
            {'params': head_decay, 'lr': lr, 'weight_decay': weight_decay},
            {'params': head_no_decay, 'lr': lr, 'weight_decay': 0.0},
        ]

    def forward_features(self, x):
        x = self.backbone(x)[-1]
        x = self.proj(x)

        # (B, C, H, W) -> (B, H*W, C)
        x = x.flatten(2).transpose(1, 2)

        cls = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls, x), dim=1)
        x = self.pos_drop(x + self.pos_embed)

        for block in self.blocks:
            x = block(x)

        return self.norm(x)

    def forward(self, x):
        x = self.forward_features(x)
        # Classify from the CLS token.
        return self.head(self.head_drop(x[:, 0]))


def build_model(config, num_classes):
    """Construct the model from a parsed config dict."""
    model_cfg = config['model']
    return HybridCNNTransformer(
        num_classes=num_classes,
        img_size=config['data']['img_size'],
        backbone=model_cfg['backbone'],
        pretrained=model_cfg['pretrained'],
        out_index=model_cfg['out_index'],
        embed_dim=model_cfg['embed_dim'],
        depth=model_cfg['depth'],
        num_heads=model_cfg['num_heads'],
        mlp_ratio=model_cfg['mlp_ratio'],
        dropout=model_cfg['dropout'],
        drop_path=model_cfg.get('drop_path', 0.0),
    )
