import os, json, torch
import numpy as np
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import matplotlib.pyplot as plt

from dataset import KeypointDataset
from model import HeatmapNet, RegressionNet
from evaluate import extract_keypoints_from_heatmaps, compute_pck

def _run_train_heatmap(ds_tr, ds_va, device, epochs=5, bs=32, lr=1e-3):
    dl_tr = DataLoader(ds_tr, batch_size=bs, shuffle=True,  num_workers=2)
    dl_va = DataLoader(ds_va, batch_size=bs, shuffle=False, num_workers=2)
    net = HeatmapNet(num_keypoints=5).to(device)
    opt = optim.Adam(net.parameters(), lr=lr)
    crit = nn.MSELoss()
    best = 1e9
    for ep in range(epochs):
        net.train()
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            p = net(x)
            if p.shape[-2:] != y.shape[-2:]:
                p = F.interpolate(p, size=y.shape[-2:], mode='bilinear', align_corners=False)
            loss = crit(p, y)
            opt.zero_grad(); loss.backward(); opt.step()

        net.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for x, y in dl_va:
                x, y = x.to(device), y.to(device)
                p = net(x)
                if p.shape[-2:] != y.shape[-2:]:
                    p = F.interpolate(p, size=y.shape[-2:], mode='bilinear', align_corners=False)
                loss = crit(p, y)
                tot += loss.item(); n += 1
        if tot/max(n,1) < best: best = tot/max(n,1)
    return net


def _run_train_regress(ds_tr, ds_va, device, epochs=5, bs=32, lr=1e-3):
    dl_tr = DataLoader(ds_tr, batch_size=bs, shuffle=True,  num_workers=2)
    dl_va = DataLoader(ds_va, batch_size=bs, shuffle=False, num_workers=2)
    net = RegressionNet(num_keypoints=5).to(device)
    opt = optim.Adam(net.parameters(), lr=lr)
    crit = nn.MSELoss()
    for ep in range(epochs):
        net.train()
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            p = net(x); loss = crit(p, y)
            opt.zero_grad(); loss.backward(); opt.step()
    return net

def ablation_study(dataset_root, model_class, epochs = 5):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tr_img = os.path.join(dataset_root, 'train')
    va_img = os.path.join(dataset_root, 'val')
    tr_ann = os.path.join(dataset_root, 'train_annotations.json')
    va_ann = os.path.join(dataset_root, 'val_annotations.json')

    res = {'model': model_class, 'runs': []}

    if model_class == 'heatmap':
        for hm in [32, 64, 128]:
            for sg in [1.0, 2.0, 3.0, 4.0]:
                ds_tr = KeypointDataset(tr_img, tr_ann, output_type='heatmap', heatmap_size=hm, sigma=sg)
                ds_va = KeypointDataset(va_img, va_ann, output_type='heatmap', heatmap_size=hm, sigma=sg)
                net = _run_train_heatmap(ds_tr, ds_va, device, epochs=epochs)
                dl_va = DataLoader(ds_va, batch_size=32, shuffle=False, num_workers=2)
                all_pred, all_gt = [], []
                with torch.no_grad():
                    for x, y in dl_va:
                        x = x.to(device)
                        p = net(x)                                # [B,5,H,W]
                        if p.shape[-2:] != (ds_va.hm_size, ds_va.hm_size):
                            p = F.interpolate(p, size=(ds_va.hm_size, ds_va.hm_size), mode='bilinear', align_corners=False)
                        kp = extract_keypoints_from_heatmaps(p, img_size=128)  # [B,5,2]
                        all_pred.append(kp.cpu())
                    
                kps_va = []
                for it in ds_va.items:
                    kps_va.append(torch.tensor(it['keypoints'], dtype=torch.float32))
                all_gt = torch.stack(kps_va, dim=0)                     # [N,5,2]
                all_pred = torch.cat(all_pred, dim=0)[:all_gt.size(0)]  
                pck = compute_pck(all_pred, all_gt, [0.1], normalize_by='bbox')[0.1]
                res['runs'].append({'heatmap': hm, 'sigma': sg, 'pck@0.1': float(pck)})
    else:
        ds_tr = KeypointDataset(tr_img, tr_ann, output_type='regression')
        ds_va = KeypointDataset(va_img, va_ann, output_type='regression')
        net = _run_train_regress(ds_tr, ds_va, device, epochs=epochs)

        dl_va = DataLoader(ds_va, batch_size=32, shuffle=False, num_workers=2)
        preds = []
        with torch.no_grad():
            for x, y in dl_va:
                x = x.to(device)
                p = net(x).cpu().view(-1, 5, 2) * 128.0               
                preds.append(p)
        preds = torch.cat(preds, 0)
        gts = []
        for it in ds_va.items:
            gts.append(torch.tensor(it['keypoints'], dtype=torch.float32))
        gts = torch.stack(gts, 0)
        pck = compute_pck(preds, gts,[0.1], normalize_by='bbox')[0.1]
        res['runs'].append({'pck@0.1': float(pck)})

    os.makedirs('results', exist_ok=True)
    with open('results/ablation.json', 'w') as f:
        json.dump(res, f, indent=2)
    return res

def analyze_failure_cases(model_pair, dl, th=0.1, save_dir='results/visualizations'):
    os.makedirs(save_dir, exist_ok=True)
    hnet, rnet, device = model_pair
    from evaluate import extract_keypoints_from_heatmaps, compute_pck, visualize_predictions

    ok_h_only, ok_r_only, both_bad = 0, 0, 0
    cnt = 0
    with torch.no_grad():
        for x, _ in dl:
            x = x.to(device)
            h = hnet(x)                                            # [B,5,H,W]
            hk = extract_keypoints_from_heatmaps(h, img_size=128)  # [B,5,2]
            r = rnet(x).view(-1, 5, 2) * 128.0                     # [B,5,2]
            break
    
    return {'note': 'set DataLoader(batch_size=1) and implement per-sample save if needed.'}

def plot_ablation(json_path='results/ablation.json', out_dir='results/visualizations'):
    os.makedirs(out_dir, exist_ok=True)
    with open(json_path, 'r') as f:
        res = json.load(f)

    runs = res.get('runs', [])
    if not runs or res.get('model') != 'heatmap':
        print('[plot_ablation] nothing to plot (need heatmap runs)')
        return

    H = sorted({int(r['heatmap']) for r in runs})
    S = sorted({float(r['sigma']) for r in runs})
    M = np.full((len(H), len(S)), np.nan, dtype=np.float32)
    for r in runs:
        i = H.index(int(r['heatmap']))
        j = S.index(float(r['sigma']))
        M[i, j] = float(r['pck@0.1'])

    plt.figure(figsize=(6, 3.5))
    im = plt.imshow(M, vmin=0.0, vmax=1.0, cmap='viridis', aspect='auto')
    plt.colorbar(im, fraction=0.046, pad=0.04, label='PCK@0.1')
    plt.yticks(range(len(H)), H); plt.xticks(range(len(S)), S)
    plt.ylabel('heatmap size'); plt.xlabel('sigma')
    for i in range(len(H)):
        for j in range(len(S)):
            if not np.isnan(M[i, j]):
                plt.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', color='w', fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'ablation_heatmap_sigma_res.png'), dpi=150)
    plt.close()

    plt.figure(figsize=(6, 3.5))
    for i, h in enumerate(H):
        plt.plot(S, M[i], marker='o', label=f'H{h}')
    plt.xlabel('sigma'); plt.ylabel('PCK@0.1'); plt.ylim(0,1)
    plt.grid(True, ls='--', alpha=0.3); plt.legend(title='heatmap size')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'ablation_lines_sigma_by_res.png'), dpi=150)
    plt.close()
    print('[plot_ablation] saved figures to', out_dir)



if __name__ == "__main__":
    import argparse, os, torch
    from torch.utils.data import DataLoader
    from evaluate import visualize_predictions

    parser = argparse.ArgumentParser()
    parser.add_argument('--task', required=True, choices=['ablation', 'failures'])
    parser.add_argument('--root', default='datasets/keypoints')
    parser.add_argument('--model', default='heatmap', choices=['heatmap', 'regression'])
    parser.add_argument('--limit', type=int, default=30)   
    parser.add_argument('--th', type=float, default=0.10)  
    parser.add_argument('--epochs', type=int, default=5)  
    parser.add_argument('--plot', action='store_true')    
    args = parser.parse_args()

    def _find_root(root_hint):
        cands = [root_hint,
                 os.path.join(os.path.dirname(__file__), 'datasets', 'keypoints'),
                 os.path.join(os.path.dirname(__file__), '..', 'datasets', 'keypoints')]
        for p in cands:
            if os.path.exists(os.path.join(p, 'val_annotations.json')): return p
        raise FileNotFoundError("can't find datasets/keypoints")

    root = _find_root(args.root)

    if args.task == 'ablation':
        out = ablation_study(root, args.model, epochs=args.epochs)
        print(out)
        if args.plot and args.model == 'heatmap':
            plot_ablation('results/ablation.json', 'results/visualizations')


    elif args.task == 'failures':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        ds_h = KeypointDataset(os.path.join(root,'val'),
                               os.path.join(root,'val_annotations.json'),
                               output_type='heatmap', heatmap_size=64, sigma=2.0)
        ds_r = KeypointDataset(os.path.join(root,'val'),
                               os.path.join(root,'val_annotations.json'),
                               output_type='regression')
        dl = DataLoader(ds_h, batch_size=1, shuffle=False)

        hnet = HeatmapNet(5).to(device); hnet.load_state_dict(torch.load('results/heatmap_model.pth', map_location=device)); hnet.eval()
        rnet = RegressionNet(5).to(device); rnet.load_state_dict(torch.load('results/regression_model.pth', map_location=device)); rnet.eval()

        os.makedirs('results/visualizations/fail', exist_ok=True)
        saved = 0
        with torch.no_grad():
            for i,(xh,_) in enumerate(dl):
                if saved >= args.limit: break
                x = xh.to(device)
                kp_h = extract_keypoints_from_heatmaps(hnet(x), img_size=128)[0].cpu()
                kp_r = (rnet(x).view(1,5,2) * 128.0)[0].cpu()
                gt = torch.tensor(ds_h.items[i]['keypoints'], dtype=torch.float32)

                def ok(pred):
                    return compute_pck(pred.unsqueeze(0), gt.unsqueeze(0), [args.th], 'bbox')[args.th] >= 1.0

                oh, orr = ok(kp_h), ok(kp_r)
                if oh and not orr:
                    visualize_predictions(xh[0], kp_r, gt, f'results/visualizations/fail/regression_fail_{i}.png'); saved+=1
                elif orr and not oh:
                    visualize_predictions(xh[0], kp_h, gt, f'results/visualizations/fail/heatmap_fail_{i}.png'); saved+=1
                elif (not oh) and (not orr):
                    visualize_predictions(xh[0], kp_h, gt, f'results/visualizations/fail/both_fail_h_{i}.png')
                    visualize_predictions(xh[0], kp_r, gt, f'results/visualizations/fail/both_fail_r_{i}.png'); saved+=1
        print('saved failure cases to results/visualizations/fail')
