import torch
import numpy as np

def generate_anchors(fmap_sizes, scales, img_size=224):
    
    all_anchors = []
    for (H, W), scs in zip(fmap_sizes, scales):
        stride = img_size / H  #
        anchors = []
        for i in range(H):
            for j in range(W):
                cx = (j + 0.5) * stride
                cy = (i + 0.5) * stride
                for s in scs:
                    x1 = cx - s/2
                    y1 = cy - s/2
                    x2 = cx + s/2
                    y2 = cy + s/2
                    anchors.append([x1, y1, x2, y2])
        anchors = torch.tensor(anchors, dtype=torch.float32)
        all_anchors.append(anchors)
    return all_anchors


def compute_iou(boxes1, boxes2):
    
    N = boxes1.size(0)
    M = boxes2.size(0)

    b1 = boxes1.unsqueeze(1).expand(N, M, 4)
    b2 = boxes2.unsqueeze(0).expand(N, M, 4)

    x1 = torch.max(b1[...,0], b2[...,0])
    y1 = torch.max(b1[...,1], b2[...,1])
    x2 = torch.min(b1[...,2], b2[...,2])
    y2 = torch.min(b1[...,3], b2[...,3])

    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)

    area1 = (boxes1[:,2]-boxes1[:,0]) * (boxes1[:,3]-boxes1[:,1])
    area2 = (boxes2[:,2]-boxes2[:,0]) * (boxes2[:,3]-boxes2[:,1])
    area1 = area1.unsqueeze(1).expand_as(inter)
    area2 = area2.unsqueeze(0).expand_as(inter)

    union = area1 + area2 - inter
    return inter / union

def match_anchors_to_targets(anchors, t_boxes, t_labels, pos_thr=0.5, neg_thr=0.3):
   
    A = anchors.size(0)
    matched_labels = torch.zeros(A, dtype=torch.long)
    matched_boxes = torch.zeros((A,4), dtype=torch.float32)

    if t_boxes.numel() == 0:
        neg_mask = torch.ones(A, dtype=torch.bool)
        pos_mask = torch.zeros(A, dtype=torch.bool)
        return matched_labels, matched_boxes, pos_mask, neg_mask

    iou = compute_iou(anchors, t_boxes)  # [A,T]
    iou_max, idx = iou.max(dim=1)

    pos_mask = iou_max >= pos_thr
    neg_mask = iou_max < neg_thr

    matched_boxes[pos_mask] = t_boxes[idx[pos_mask]]
    matched_labels[pos_mask] = t_labels[idx[pos_mask]] + 1  

    return matched_labels, matched_boxes, pos_mask, neg_mask
