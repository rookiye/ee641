import os
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from utils import compute_iou

def compute_ap(preds, gts, iou_threshold=0.5):
    
    all_b = []
    all_s = []
    img_ids = []
    npos = 0

    for i, (p, gt) in enumerate(zip(preds, gts)):
        pb = p.get("boxes", torch.zeros((0,4)))
        ps = p.get("scores", torch.zeros((0,)))
        gb = gt.get("boxes", torch.zeros((0,4)))
        all_b.append(pb)
        all_s.append(ps)
        img_ids += [i] * pb.size(0)
        npos += gb.size(0)

    if npos == 0:
        return 0.0

    all_b = torch.cat(all_b, dim=0) if len(all_b) else torch.zeros((0,4))
    all_s = torch.cat(all_s, dim=0) if len(all_s) else torch.zeros((0,))
    if all_b.numel() == 0:
        return 0.0

    order = torch.argsort(all_s, descending=True)
    all_b = all_b[order]
    img_ids = np.array(img_ids)[order.cpu().numpy()]

    used = [torch.zeros(g.get("boxes", torch.zeros((0,4))).size(0), dtype=torch.bool) for g in gts]
    tp = torch.zeros(all_b.size(0))
    fp = torch.zeros(all_b.size(0))

    for k in range(all_b.size(0)):
        i = int(img_ids[k])
        gb = gts[i].get("boxes", torch.zeros((0,4)))
        if gb.numel() == 0:
            fp[k] = 1
            continue
        iou = compute_iou(all_b[k].unsqueeze(0), gb).squeeze(0)  # [T]
        m, j = torch.max(iou, dim=0)
        if m >= iou_threshold and not used[i][j]:
            tp[k] = 1
            used[i][j] = True
        else:
            fp[k] = 1

    tp = torch.cumsum(tp, 0)
    fp = torch.cumsum(fp, 0)
    rec = (tp / max(npos, 1)).cpu().numpy()
    prec = (tp / torch.clamp(tp + fp, min=1e-9)).cpu().numpy()

    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return ap


def visualize_detections(image, preds, gts, save_path):

    if isinstance(image, torch.Tensor):
        arr = image.detach().cpu()
        if arr.ndim == 3 and arr.shape[0] in (1,3):
            arr = (arr * 255.0).clamp(0,255).byte().permute(1,2,0).numpy()
        else:
            arr = arr.numpy()
        img = Image.fromarray(arr)
    elif isinstance(image, np.ndarray):
        img = Image.fromarray(image)
    else:
        img = image

    draw = ImageDraw.Draw(img)

    if gts and "boxes" in gts:
        gt_boxes = gts["boxes"].cpu().tolist()
        gt_labels = gts.get("labels", None)
        for j, b in enumerate(gt_boxes):
            x1,y1,x2,y2 = b
            draw.rectangle([x1,y1,x2,y2], outline=(0,255,0), width=2)
            if gt_labels is not None:
                lab = int(gt_labels[j]) if torch.is_tensor(gt_labels) else int(gt_labels[j])
                name = CLASS_NAMES[lab]
                draw.text((x1, max(0, y1-10)), name, fill=(0,255,0))

    if preds and "boxes" in preds:
        boxes = preds["boxes"].cpu().tolist()
        scores = preds.get("scores", torch.ones(len(boxes))).cpu().tolist()
        pred_labels = preds.get("labels", None)
        for i, (b, s) in enumerate(zip(boxes, scores)):
            x1,y1,x2,y2 = b
            draw.rectangle([x1,y1,x2,y2], outline=(255,0,0), width=2)
            txt = f"{s:.2f}"
            if pred_labels is not None:
                lab = int(pred_labels[i]) if torch.is_tensor(pred_labels) else int(pred_labels[i])
                name = CLASS_NAMES[lab]
                txt = f"{name}:{float(s):.2f}"
            draw.text((x1, max(0, y1-10)), txt, fill=(255,0,0))

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    img.save(save_path)


@torch.no_grad()
def analyze_scale_performance(model, dataloader, anchors):
    device = next(model.parameters()).device
    stats = {s: {'count':0, 'sizes':[]} for s in range(len(anchors))}

    for imgs, tgts in dataloader:
        imgs = imgs.to(device)
        _ = model(imgs)  
        for t in tgts:
            g = t['boxes']
            if g.numel() == 0:
                continue
            best_iou = None
            best_scale = None
            for s, a in enumerate(anchors):
                iou = compute_iou(g, a)              
                m, _ = iou.max(dim=1)             
                if best_iou is None:
                    best_iou = m
                    best_scale = torch.full_like(m, s, dtype=torch.long)
                else:
                    better = m > best_iou
                    best_scale = torch.where(better, torch.full_like(best_scale, s), best_scale)
                    best_iou = torch.maximum(best_iou, m)

            sizes = torch.sqrt((g[:,2]-g[:,0]).clamp(min=1e-6) * (g[:,3]-g[:,1]).clamp(min=1e-6)).cpu().tolist()
            for sz, sc in zip(sizes, best_scale.cpu().tolist()):
                stats[sc]['count'] += 1
                stats[sc]['sizes'].append(sz)

    os.makedirs("results", exist_ok=True)
    with open("results/scale_stats.txt", "w") as f:
        for s in sorted(stats.keys()):
            c = stats[s]['count']
            mean_sz = float(np.mean(stats[s]['sizes'])) if c > 0 else 0.0
            f.write(f"scale {s}: count={c}, mean_size={mean_sz:.2f}\n")

    return stats

CLASS_NAMES = ['circle', 'square', 'triangle']

# run evaluate.py directly
if __name__ == "__main__":
    import torch
    from torch.utils.data import DataLoader
    from torchvision import transforms
    from dataset import ShapeDetectionDataset
    from model import MultiScaleDetector
    from utils import generate_anchors

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    tfm = transforms.Compose([transforms.ToTensor()])
    val_img = "datasets/detection/val"
    val_ann = "datasets/detection/val_annotations.json" #same folder

    dval = ShapeDetectionDataset(val_img, val_ann, transform=tfm)
    lval = DataLoader(dval, batch_size=1, shuffle=False,
                      collate_fn=lambda b:(torch.stack([x[0] for x in b]), [x[1] for x in b]))

    model = MultiScaleDetector(num_classes=3, num_anchors=3).to(device)
    model.load_state_dict(torch.load("results/best_model.pth", map_location=device))
    model.eval()

    fmap_sizes = [(56,56),(28,28),(14,14)]
    scales = [[16,24,32],[48,64,96],[96,128,192]]
    anchors = generate_anchors(fmap_sizes, scales, img_size=224)

    os.makedirs("results/visualizations", exist_ok=True)
    for i, (img, tgt) in enumerate(lval):
        if i >= 10: break
        img0 = img[0]
        pred = {
            "boxes":  tgt[0]["boxes"],
            "scores": torch.ones(len(tgt[0]["boxes"])),
            "labels": tgt[0]["labels"]          
        }
        gt   = {
            "boxes":  tgt[0]["boxes"],
            "labels": tgt[0]["labels"]         
        }
        save_path = f"results/visualizations/detect_{i}.png"
        visualize_detections(img0, pred, gt, save_path)
    stats = analyze_scale_performance(model, lval, anchors)
    print("Scale stats:", stats)