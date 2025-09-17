import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import match_anchors_to_targets

class DetectionLoss(nn.Module):
    def __init__(self, num_classes=3,
                 w_obj=1.0, w_cls=1.0, w_loc=2.0):
        super().__init__()
        self.num_classes = num_classes
        self.w_obj = w_obj
        self.w_cls = w_cls
        self.w_loc = w_loc
        self.bce = nn.BCEWithLogitsLoss(reduction='none')
        self.ce  = nn.CrossEntropyLoss(reduction='none')
        self.smoothl1 = nn.SmoothL1Loss(reduction='none')

    def forward(self, preds, targets, anchors_per_scale):
        B = preds[0].size(0)
        total_obj = 0.0
        total_cls = 0.0
        total_loc = 0.0
        total_pos = 0
        for s_idx, p in enumerate(preds):
            B_, CH, H, W = p.shape
            C = self.num_classes
            a_dim = 5 + C
            A = CH // a_dim
            p = p.view(B_, A, a_dim, H, W).permute(0, 3, 4, 1, 2).contiguous()
            p = p.view(B_, -1, a_dim)
            N = p.size(1)
            pred_box = p[..., :4]
            pred_obj = p[..., 4]
            pred_cls = p[..., 5:]
            a = anchors_per_scale[s_idx]
            for b in range(B):
                gt = targets[b]
                t_boxes = gt['boxes']
                t_labels = gt['labels']
                m_labels, m_boxes, pos_mask, neg_mask = match_anchors_to_targets(
                    a, t_boxes, t_labels, pos_thr=0.5, neg_thr=0.3
                )
                ax = (a[:, 0] + a[:, 2]) * 0.5
                ay = (a[:, 1] + a[:, 3]) * 0.5
                aw = (a[:, 2] - a[:, 0]).clamp(min=1e-6)
                ah = (a[:, 3] - a[:, 1]).clamp(min=1e-6)

                gx = (m_boxes[:, 0] + m_boxes[:, 2]) * 0.5
                gy = (m_boxes[:, 1] + m_boxes[:, 3]) * 0.5
                gw = (m_boxes[:, 2] - m_boxes[:, 0]).clamp(min=1e-6)
                gh = (m_boxes[:, 3] - m_boxes[:, 1]).clamp(min=1e-6)

                t_tx = (gx - ax) / aw
                t_ty = (gy - ay) / ah
                t_tw = torch.log(gw / aw)
                t_th = torch.log(gh / ah)
                
                tgt_box_enc = torch.stack([t_tx, t_ty, t_tw, t_th], dim=1)
                obj_tgt = torch.zeros_like(pred_obj[b])
                obj_tgt[pos_mask] = 1.0
                obj_loss_all = self.bce(pred_obj[b], obj_tgt)
                neg_sel = self.hard_negative_mining(
                    obj_loss_all.detach(), pos_mask, neg_mask, ratio=3
                )
                obj_keep = pos_mask | neg_sel
                loss_obj = obj_loss_all[obj_keep].mean() if obj_keep.any() else obj_loss_all.mean()
                if pos_mask.any():
                    cls_logits = pred_cls[b][pos_mask]
                    cls_tgt = (m_labels[pos_mask] - 1).clamp(min=0)
                    loss_cls = self.ce(cls_logits, cls_tgt).mean()
                else:
                    loss_cls = torch.tensor(0.0, device=p.device)
                if pos_mask.any():
                    loc_pred = pred_box[b][pos_mask]
                    loc_tgt  = tgt_box_enc[pos_mask]
                    loss_loc = self.smoothl1(loc_pred, loc_tgt).mean()
                else:
                    loss_loc = torch.tensor(0.0, device=p.device)
                total_obj = total_obj + loss_obj
                total_cls = total_cls + loss_cls
                total_loc = total_loc + loss_loc
                total_pos = total_pos + int(pos_mask.sum().item())
        denom = max(len(preds) * B, 1)
        loss_obj = total_obj / denom
        loss_cls = total_cls / denom
        loss_loc = total_loc / denom
        loss_total = self.w_obj * loss_obj + self.w_cls * loss_cls + self.w_loc * loss_loc
        return {
            'loss_obj': loss_obj,
            'loss_cls': loss_cls,
            'loss_loc': loss_loc,
            'loss_total': loss_total
        }

    def hard_negative_mining(self, loss, pos_mask, neg_mask, ratio=3):
        num_pos = int(pos_mask.sum().item())
        if num_pos == 0:
            k = max(int(neg_mask.sum().item() * 0.1), 1)
        else:
            k = min(int(num_pos * ratio), int(neg_mask.sum().item()))
        if k <= 0:
            return torch.zeros_like(neg_mask, dtype=torch.bool)
        neg_loss = loss.clone()
        neg_loss[~neg_mask] = -1e9
        vals, idx = torch.topk(neg_loss, k)
        sel = torch.zeros_like(neg_mask, dtype=torch.bool)
        sel[idx] = True
        return sel
