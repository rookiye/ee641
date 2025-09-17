import os, json, torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from dataset import KeypointDataset
from model import HeatmapNet, RegressionNet

def train_heatmap_model(model, dl_tr, dl_va, device, epochs=30):
    crit = nn.MSELoss()
    opt  = optim.Adam(model.parameters(), lr=1e-3)
    best = float('inf')
    log = []
    for ep in range(1, epochs+1):
        model.train()
        tr_loss, n = 0.0, 0
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            p = model(x)
            loss = crit(p, y)
            opt.zero_grad(); loss.backward(); opt.step()
            tr_loss += loss.item(); n += 1
        tr_loss /= max(n,1)

        model.eval()
        va_loss, n = 0.0, 0
        with torch.no_grad():
            for x, y in dl_va:
                x, y = x.to(device), y.to(device)
                p = model(x)
                loss = crit(p, y)
                va_loss += loss.item(); n += 1
        va_loss /= max(n,1)

        log.append({'epoch': ep, 'train_loss': tr_loss, 'val_loss': va_loss})
        print(f'[Heatmap] ep {ep:02d} | train {tr_loss:.4f} | val {va_loss:.4f}')

        if va_loss < best:
            best = va_loss
            torch.save(model.state_dict(), 'results/heatmap_model.pth')
    return log

def train_regression_model(model, dl_tr, dl_va, device, epochs=30):
    crit = nn.MSELoss()
    opt  = optim.Adam(model.parameters(), lr=1e-3)
    best = float('inf')
    log = []
    for ep in range(1, epochs+1):
        model.train()
        tr_loss, n = 0.0, 0
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            p = model(x)
            loss = crit(p, y)
            opt.zero_grad(); loss.backward(); opt.step()
            tr_loss += loss.item(); n += 1
        tr_loss /= max(n,1)

        model.eval()
        va_loss, n = 0.0, 0
        with torch.no_grad():
            for x, y in dl_va:
                x, y = x.to(device), y.to(device)
                p = model(x)
                loss = crit(p, y)
                va_loss += loss.item(); n += 1
        va_loss /= max(n,1)

        log.append({'epoch': ep, 'train_loss': tr_loss, 'val_loss': va_loss})
        print(f'[Regress] ep {ep:02d} | train {tr_loss:.4f} | val {va_loss:.4f}')

        if va_loss < best:
            best = va_loss
            torch.save(model.state_dict(), 'results/regression_model.pth')
    return log

def main():
    os.makedirs('results', exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    base = os.path.dirname(os.path.abspath(__file__))
    cands = [os.path.join(base, 'datasets', 'keypoints'),
             os.path.join(base, '..', 'datasets', 'keypoints')] # Here I put the dataset in the same folder
    droot = next((p for p in cands if os.path.exists(p)), None)
    if droot is None:
        raise FileNotFoundError('cannot find datasets/keypoints')

    tr_img = os.path.join(droot, 'train')
    va_img = os.path.join(droot, 'val')
    tr_ann = os.path.join(droot, 'train_annotations.json')
    va_ann = os.path.join(droot, 'val_annotations.json')

    ds_tr_h = KeypointDataset(tr_img, tr_ann, output_type='heatmap', heatmap_size=64, sigma=2.0)
    ds_va_h = KeypointDataset(va_img, va_ann, output_type='heatmap', heatmap_size=64, sigma=2.0)
    dl_tr_h = DataLoader(ds_tr_h, batch_size=32, shuffle=True,  num_workers=2)
    dl_va_h = DataLoader(ds_va_h, batch_size=32, shuffle=False, num_workers=2)

    ds_tr_r = KeypointDataset(tr_img, tr_ann, output_type='regression')
    ds_va_r = KeypointDataset(va_img, va_ann, output_type='regression')
    dl_tr_r = DataLoader(ds_tr_r, batch_size=32, shuffle=True,  num_workers=2)
    dl_va_r = DataLoader(ds_va_r, batch_size=32, shuffle=False, num_workers=2)

    heatmap_net = HeatmapNet(num_keypoints=5).to(device)
    regress_net = RegressionNet(num_keypoints=5).to(device)

    log_h = train_heatmap_model(heatmap_net, dl_tr_h, dl_va_h, device, epochs=30)
    log_r = train_regression_model(regress_net, dl_tr_r, dl_va_r, device, epochs=30)

    with open('results/training_log.json', 'w') as f:
        json.dump({'heatmap': log_h, 'regression': log_r}, f, indent=2)

if __name__ == '__main__':
    main()
