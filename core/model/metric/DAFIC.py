import torch
from torch import nn
from torch.nn import functional as F
from core.model.metric.metric_model import MetricModel


def rearrange_data(data, num_classes, k):
    n = len(data)
    rearranged_data = torch.empty_like(data)
    for i in range(n):
        new_index = (i // k) + (i % k) * num_classes
        rearranged_data[new_index] = data[i]
    return rearranged_data


def accuracy(logits, label):
    pred = torch.argmax(logits, dim=1)
    if torch.cuda.is_available():
        return (pred == label).type(torch.cuda.FloatTensor).mean().item()
    else:
        return (pred == label).type(torch.FloatTensor).mean().item()


class SmoothCELoss(nn.Module):
    def __init__(self, eps=0.1, way=5):
        super(SmoothCELoss, self).__init__()
        self.eps = eps

    def forward(self, results, label, way=5):
        one_hot = torch.zeros_like(results).scatter(1, label.view(-1, 1), 1)
        one_hot = one_hot * (1 - self.eps) + (1 - one_hot) * self.eps / (way - 1)
        log_prb = F.log_softmax(results, dim=1)
        loss = -(one_hot * log_prb).sum(dim=1)
        loss = loss.mean()
        return loss


# Mlp and the token adaptation at the start of DAFICLayer.forward follow CPEA
# (https://github.com/FushengHao/CPEA), which publishes no license; see NOTICE.
class Mlp(nn.Module):
    def __init__(
        self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.1
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


def min_max_normalize(depth_map, eps=1e-6):
    pmin = depth_map.amin(dim=(2, 3), keepdim=True)
    pmax = depth_map.amax(dim=(2, 3), keepdim=True)
    w = (depth_map - pmin) / (pmax - pmin + eps)
    return w


class ConvINAct(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, bias=False)
        self.inorm = nn.InstanceNorm2d(out_ch, affine=True)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.inorm(self.conv(x)))


class DepthGuidedAttn(nn.Module):
    """Depth-guided Attention (DA) module"""

    def __init__(
        self,
        patch_size=16,
        attn_norm="softmax",
        tau=1.0,
        invert=False,
        detach_attn=False,
    ):
        super().__init__()
        assert attn_norm in ["softmax", "sigmoid", "None"]
        self.attn_norm = attn_norm
        self.tau = tau
        self.invert = invert
        self.detach_attn = detach_attn
        self.patch_size = patch_size

        self.stem = nn.Sequential(
            ConvINAct(1, 64, k=7, s=4, p=3),  # 224 -> 56
            ConvINAct(64, 128, k=3, s=2, p=1),  # 56 -> 28
            nn.AdaptiveAvgPool2d((14, 14)),
        )
        self.head = nn.Sequential(
            nn.Conv2d(128, 1, kernel_size=1, bias=True)  # logits: [B,1,14,14]
        )

    def forward(self, depth):  # [B,1,224,224]
        x = depth
        x = torch.clamp(x, 0, 1)

        if self.invert:
            x = 1.0 - x

        feat = self.stem(x)  # [B,128,14,14]
        logits = self.head(feat)  # [B, 1, 14,14]
        B, _, H14, W14 = logits.shape
        assert H14 * W14 == (224 // self.patch_size) * (224 // self.patch_size) == 196

        if self.attn_norm == "softmax":
            a = logits.view(B, -1)  # [B,196]
            a = torch.softmax(a / self.tau, dim=-1).unsqueeze(-1)  # [B,196,1]
            a = a / (a.mean(dim=1, keepdim=True) + 1e-6)
        elif self.attn_norm == "sigmoid":
            a = torch.sigmoid(logits)  # [B,1,14,14] in (0,1)
            a = a.view(B, -1, 1)  # [B,196,1]
            a = a / (a.mean(dim=1, keepdim=True) + 1e-6)
        else:  # None
            a = logits.view(B, -1, 1)

        if self.detach_attn:
            a = a.detach()
        return a  # [B,196,1]


class DAFICLayer(nn.Module):
    """Depth-guided Geometric Adaptation (DGA) layer/module."""

    def __init__(self, tau=0.1, tau_scale=100, alpha=0.5, in_dim=384):
        super(DAFICLayer, self).__init__()
        self.tau = tau
        self.tau_scale = tau_scale
        self.alpha = alpha

        self.fc = Mlp(in_features=in_dim, hidden_features=int(in_dim / 4), out_features=in_dim)
        self.fc_norm = nn.LayerNorm(in_dim)

        self.depth_guided_attn = DepthGuidedAttn(
            patch_size=16,
            attn_norm="None",
            tau=1.0,
            invert=False,
            detach_attn=False,
        )
        
        self.depthAttn_scale = nn.Parameter(torch.tensor(10.0))
        self.logit_scale = nn.Parameter(torch.ones([]) * (1 / 0.07))
        self.bi_mhm_scale = nn.Parameter(torch.tensor(20.0))

    def forward(self, feat_query, feat_shot, shot, depth_shot, depth_query, labels=None):
        # query: Q x n x C
        # feat_shot: KS x n x C
        _, n, c = feat_query.size()

        feat_query = self.fc(torch.mean(feat_query, dim=1, keepdim=True)) + feat_query
        feat_shot = self.fc(torch.mean(feat_shot, dim=1, keepdim=True)) + feat_shot
        feat_query = self.fc_norm(feat_query)
        feat_shot = self.fc_norm(feat_shot)

        query_class = feat_query[:, 0, :].unsqueeze(1)
        query_image = feat_query[:, 1:, :]

        support_class = feat_shot[:, 0, :].unsqueeze(1)
        support_image = feat_shot[:, 1:, :]

        depth = torch.cat([depth_shot, depth_query], dim=0)
        depth = min_max_normalize(depth)

        depth_attn = self.depth_guided_attn(depth)
        shot_attn, query_attn = depth_attn[: feat_shot.size(0)], depth_attn[feat_shot.size(0) :]

        feat_query_fused = (query_image * query_attn * self.depthAttn_scale) + 2.0 * query_class
        feat_shot_fused = (support_image * shot_attn * self.depthAttn_scale) + 2.0 * support_class

        global_loss = torch.tensor(0.0, device=feat_query_fused.device)
        if labels is not None:
            q_global = feat_query_fused.mean(dim=1)  
            s_global = feat_shot_fused.mean(dim=1)  
            q_global = F.normalize(q_global, p=2, dim=-1)
            s_proto = s_global.contiguous().reshape(shot, -1, c).mean(dim=0)
            s_proto = F.normalize(s_proto, p=2, dim=-1)

            global_sim_matrix = torch.matmul(q_global, s_proto.t()) * self.logit_scale
            global_loss = F.cross_entropy(global_sim_matrix, labels)

        feat_query_final = F.normalize(feat_query_fused, p=2, dim=-1)
        L = feat_shot_fused.size(1)
        feat_shot_final = feat_shot_fused.contiguous().reshape(shot, -1, L, c)
        feat_shot_final = feat_shot_final.mean(dim=0)
        feat_shot_final = F.normalize(feat_shot_final, p=2, dim=-1)

        patch_sim_matrix = torch.einsum("q i c, s j c -> q s i j", feat_query_final, feat_shot_final)
        max_q2s, _ = patch_sim_matrix.max(dim=3)
        score_q2s = max_q2s.mean(dim=2) 
        max_s2q, _ = patch_sim_matrix.max(dim=2)
        score_s2q = max_s2q.mean(dim=2)  
        results = (score_q2s + score_s2q) / 2.0
        results = results * self.bi_mhm_scale

        return results, global_loss



class DAFIC(MetricModel):

    def __init__(self, in_dim=384, **kwargs):
        super(DAFIC, self).__init__(**kwargs)
        self.loss_func = SmoothCELoss()
        self.tau = kwargs.get("cpes_tau", 0.1)
        self.tau_scale = kwargs.get("cpes_tau_scale", 100)
        self.alpha = kwargs.get("cpes_alpha", 0.5)
        self.contrastive_weight = 1.0
        self.dafic = DAFICLayer(self.tau, self.tau_scale, self.alpha, in_dim=384)

    def set_forward(self, batch):
        if torch.cuda.is_available():
            data, _, depth = [_.cuda() for _ in batch]
        else:
            data, _, depth = batch[0], batch[1], batch[2]
        data = rearrange_data(data, self.way_num, self.shot_num + self.query_num)
        label = torch.arange(self.way_num).repeat(self.query_num).long().to(self.device)
        p = self.shot_num * self.way_num
        data_shot, data_query = data[:p], data[p:]
        depth_shot, depth_query = depth[:p], depth[p:]
        feat_shot, feat_query = self.emb_func(data_shot), self.emb_func(data_query)
        results, _ = self.dafic(feat_query, feat_shot, self.shot_num, depth_shot, depth_query, labels=None)
        acc = 100 * accuracy(results.data, label)
        return results, acc

    def set_forward_loss(self, batch):
        if torch.cuda.is_available():
            data, _, depth = [_.cuda() for _ in batch]
        else:
            data, _, depth = batch[0], batch[1], batch[2]
        data = rearrange_data(data, self.way_num, self.shot_num + self.query_num)
        label = torch.arange(self.way_num).repeat(self.query_num).long().to(self.device)
        p = self.shot_num * self.way_num
        data_shot, data_query = data[:p], data[p:]
        depth_shot, depth_query = depth[:p], depth[p:]
        feat_shot, feat_query = self.emb_func(data_shot), self.emb_func(data_query)
        results, global_loss = self.dafic(feat_query, feat_shot, self.shot_num, depth_shot, depth_query, labels=label)
        acc = 100 * accuracy(results.data, label)
        main_loss = self.loss_func(results, label, self.way_num)
        total_loss = main_loss + self.contrastive_weight * global_loss
        return results, acc, total_loss
