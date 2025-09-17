# train.py
import os, json, torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms

from dataset import ShapeDetectionDataset
from model import MultiScaleDetector
from loss import DetectionLoss
from utils import generate_anchors

def collate(batch):
    imgs, tgts = zip(*batch)
    imgs = torch.stack(imgs, dim=0)
    return imgs, list(tgts)

def train_epoch(model, loader, crit, opt, device, anchors):
    model.train()
    tot = {'obj':0.0,'cls':0.0,'loc':0.0,'sum':0.0}
    n = 0
    for imgs, tgts in loader:
        imgs = imgs.to(device)
        tgts = [{k:v.to(device) for k,v in t.items()} for t in tgts]
        preds = model(imgs)
        loss = crit(preds, tgts, anchors)
        opt.zero_grad()
        loss['loss_total'].backward()
        opt.step()
        for k in ['loss_obj','loss_cls','loss_loc','loss_total']:
            key = 'obj' if k=='loss_obj' else 'cls' if k=='loss_cls' else 'loc' if k=='loss_loc' else 'sum'
            tot[key] += loss[k].item()
        n += 1
    for k in tot: tot[k] /= max(n,1)
    return tot

@torch.no_grad()
def validate(model, loader, crit, device, anchors):
    model.eval()
    tot = {'obj':0.0,'cls':0.0,'loc':0.0,'sum':0.0}
    n = 0
    for imgs, tgts in loader:
        imgs = imgs.to(device)
        tgts = [{k:v.to(device) for k,v in t.items()} for t in tgts]
        preds = model(imgs)
        loss = crit(preds, tgts, anchors)
        for k in ['loss_obj','loss_cls','loss_loc','loss_total']:
            key = 'obj' if k=='loss_obj' else 'cls' if k=='loss_cls' else 'loc' if k=='loss_loc' else 'sum'
            tot[key] += loss[k].item()
        n += 1
    for k in tot: tot[k] /= max(n,1)
    return tot

def main():
    bs = 16
    lr = 0.001
    epochs = 50
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_img = 'datasets/detection/train'
    val_img   = 'datasets/detection/val'
    train_ann = 'datasets/detection/train_annotations.json'
    val_ann   = 'datasets/detection/val_annotations.json'

    tfm = transforms.Compose([
        transforms.ToTensor()
    ])

    dtrain = ShapeDetectionDataset(train_img, train_ann, transform=tfm)
    dval   = ShapeDetectionDataset(val_img,   val_ann,   transform=tfm)

    ltrain = DataLoader(dtrain, batch_size=bs, shuffle=True,  num_workers=2, collate_fn=collate)
    lval   = DataLoader(dval,   batch_size=bs, shuffle=False, num_workers=2, collate_fn=collate)

    model = MultiScaleDetector(num_classes=3, num_anchors=3).to(device)
    crit = DetectionLoss(num_classes=3, w_obj=1.0, w_cls=1.0, w_loc=2.0)
    opt = optim.SGD(model.parameters(), lr=lr, momentum=0.9)

    fmap_sizes = [(56,56),(28,28),(14,14)]
    scales = [[32,48,64],[64,96,128],[128,160,192]]
    anchors_cpu = generate_anchors(fmap_sizes, scales, img_size=224)
    anchors = [a.to(device) for a in anchors_cpu]

    os.makedirs('results', exist_ok=True)
    best = float('inf')
    log = {'train':[], 'val':[]}

    for ep in range(1, epochs+1):
        tr = train_epoch(model, ltrain, crit, opt, device, anchors)
        va = validate(model, lval, crit, device, anchors)

        log['train'].append({'epoch':ep, **tr})
        log['val'].append({'epoch':ep, **va})

        with open('results/training_log.json','w') as f:
            json.dump(log, f, indent=2)

        if va['sum'] < best:
            best = va['sum']
            torch.save(model.state_dict(), 'results/best_model.pth')

        print(f"Epoch {ep:02d} | "
              f"train sum {tr['sum']:.4f} (obj {tr['obj']:.4f} cls {tr['cls']:.4f} loc {tr['loc']:.4f}) | "
              f"val sum {va['sum']:.4f} (obj {va['obj']:.4f} cls {va['cls']:.4f} loc {va['loc']:.4f})")

if __name__ == '__main__':
    main()
