import os
import torch
import numpy as np
import matplotlib.pyplot as plt

def extract_keypoints_from_heatmaps(hm, img_size=128):
   
    B, K, H, W = hm.shape
    flat = hm.view(B, K, -1)
    idx = flat.argmax(dim=-1)                      # [B,K]
    y = (idx // W).float()
    x = (idx %  W).float()
    sx, sy = img_size / float(W), img_size / float(H)
    x = x * sx
    y = y * sy
    return torch.stack([x, y], dim=-1)             # [B,K,2]

def _norm_scale(gt, by='bbox'):
    B, K, _ = gt.shape
    if by == 'torso' and K >= 5:
        head = gt[:, 0]
        feet = (gt[:, 3] + gt[:, 4]) / 2.0         
        d = torch.norm(head - feet, dim=-1)
        d = torch.clamp(d, min=1e-6)
        return d

    x1, _ = gt[..., 0].min(dim=1)
    y1, _ = gt[..., 1].min(dim=1)
    x2, _ = gt[..., 0].max(dim=1)
    y2, _ = gt[..., 1].max(dim=1)
    d = torch.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
    d = torch.clamp(d, min=1e-6)
    return d

def compute_pck(pred, gt, ths, normalize_by='bbox'):

    pred = pred.float()
    gt = gt.float()
    N, K, _ = gt.shape
    d = torch.norm(pred - gt, dim=-1)              # [N,K]
    norm = _norm_scale(gt, by=normalize_by).unsqueeze(1) 
    d_rel = d / norm
    out = {}
    for t in ths:
        ok = (d_rel <= t).float().mean().item()
        out[float(t)] = ok
    return out

def plot_pck_curves(pck_h, pck_r, save_path):
    ths = sorted(list(set(list(pck_h.keys()) + list(pck_r.keys()))))
    y1 = [pck_h.get(t, np.nan) for t in ths]
    y2 = [pck_r.get(t, np.nan) for t in ths]
    plt.figure(figsize=(5,4))
    plt.plot(ths, y1, marker='o', label='heatmap')
    plt.plot(ths, y2, marker='o', label='regression')
    plt.xlabel('threshold'); plt.ylabel('PCK'); plt.ylim(0,1); plt.grid(True, ls='--', alpha=0.3)
    plt.legend()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

def visualize_predictions(img, pred_kp, gt_kp, save_path):

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    if torch.is_tensor(img):
        arr = img.squeeze(0).cpu().numpy() if img.ndim == 3 else img.cpu().numpy()
    else:
        arr = np.array(img)
        if arr.ndim == 3: arr = arr[...,0]
    plt.figure(figsize=(3,3))
    plt.imshow(arr, cmap='gray', vmin=0, vmax=1)
    if torch.is_tensor(gt_kp): gt_kp = gt_kp.cpu().numpy()
    if torch.is_tensor(pred_kp): pred_kp = pred_kp.cpu().numpy()
    plt.scatter(gt_kp[:,0], gt_kp[:,1], s=20, c='lime', marker='o', label='gt')
    plt.scatter(pred_kp[:,0], pred_kp[:,1], s=20, c='r', marker='x', label='pred')
    plt.axis('off'); plt.legend(loc='lower right', fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


if __name__ == "__main__":
    import argparse, os, json, torch
    from torch.utils.data import DataLoader
    from dataset import KeypointDataset
    from model import HeatmapNet, RegressionNet

    def _find_root(root_hint):
        cands = [root_hint,
                 os.path.join(os.path.dirname(__file__), 'datasets', 'keypoints'),
                 os.path.join(os.path.dirname(__file__), '..', 'datasets', 'keypoints')]
        for p in cands:
            if os.path.exists(os.path.join(p, 'val_annotations.json')): return p
        raise FileNotFoundError("can't find datasets/keypoints")

    def _plot_training_from_log(log_path, out_dir='results/visualizations'):
        os.makedirs(out_dir, exist_ok=True)
        with open(log_path, 'r') as f:
            log = json.load(f)
        def draw(name, recs, out_png):
            e  = [r['epoch'] for r in recs]
            tr = [r['train_loss'] for r in recs]
            va = [r['val_loss'] for r in recs]
            plt.figure(figsize=(5,4))
            plt.plot(e, tr, label=f'{name}-train')
            plt.plot(e, va, label=f'{name}-val')
            plt.xlabel('epoch'); plt.ylabel('loss'); plt.grid(True, ls='--', alpha=.3); plt.legend()
            plt.tight_layout(); plt.savefig(os.path.join(out_dir, out_png), dpi=150); plt.close()
        if 'heatmap' in log:    draw('heatmap',    log['heatmap'],    'training_heatmap.png')
        if 'regression' in log: draw('regression', log['regression'], 'training_regression.png')

    parser = argparse.ArgumentParser()
    parser.add_argument('--task', required=True,
                        choices=['pck', 'samples', 'stages', 'curves'])
    parser.add_argument('--root', default='datasets/keypoints')          
    parser.add_argument('--hpth', default='results/heatmap_model.pth')   
    parser.add_argument('--rpth', default='results/regression_model.pth')
    parser.add_argument('--log',  default='results/training_log.json')  
    parser.add_argument('--N', type=int, default=5)    
    parser.add_argument('--idx', type=int, default=0)   
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.task == 'curves':
        _plot_training_from_log(args.log)
        print('Saved training curves under results/visualizations/')
        raise SystemExit

    root = _find_root(args.root)
    val_img = os.path.join(root, 'val')
    val_ann = os.path.join(root, 'val_annotations.json')

    ds_h = KeypointDataset(val_img, val_ann, output_type='heatmap', heatmap_size=64, sigma=2.0)
    ds_r = KeypointDataset(val_img, val_ann, output_type='regression')
    dl_h = DataLoader(ds_h, batch_size=32, shuffle=False, num_workers=2)
    dl_r = DataLoader(ds_r, batch_size=32, shuffle=False, num_workers=2)

    hnet = HeatmapNet(5).to(device)
    rnet = RegressionNet(5).to(device)
    hnet.load_state_dict(torch.load(args.hpth, map_location=device))
    rnet.load_state_dict(torch.load(args.rpth, map_location=device))
    hnet.eval(); rnet.eval()

    os.makedirs('results/visualizations', exist_ok=True)

    if args.task == 'pck':
        preds_h, preds_r = [], []
        with torch.no_grad():
            for (xh, _), (xr, _) in zip(dl_h, dl_r):
                xh, xr = xh.to(device), xr.to(device)
                ph = hnet(xh)                                        # [B,5,64,64]
                kp_h = extract_keypoints_from_heatmaps(ph, img_size=128)
                kp_r = (rnet(xr).view(-1, 5, 2) * 128.0)
                preds_h.append(kp_h.cpu()); preds_r.append(kp_r.cpu())
        preds_h = torch.cat(preds_h, 0); preds_r = torch.cat(preds_r, 0)
        gts = torch.tensor([it['keypoints'] for it in ds_h.items], dtype=torch.float32)

        ths = [0.05, 0.10, 0.15, 0.20]
        pck_h = compute_pck(preds_h, gts, ths, normalize_by='bbox')
        pck_r = compute_pck(preds_r, gts, ths, normalize_by='bbox')
        print('PCK heatmap:', pck_h)
        print('PCK regression:', pck_r)
        plot_pck_curves(pck_h, pck_r, 'results/visualizations/pck.png')

    elif args.task == 'samples':
        with torch.no_grad():
            for i in range(min(args.N, len(ds_h))):
                xh, _ = ds_h[i]
                xr, _ = ds_r[i]
                ph = hnet(xh.unsqueeze(0).to(device))
                kp_h = extract_keypoints_from_heatmaps(ph, img_size=128)[0].cpu()
                kp_r = (rnet(xr.unsqueeze(0).to(device)).view(1,5,2) * 128.0)[0].cpu()
                gt = torch.tensor(ds_h.items[i]['keypoints'], dtype=torch.float32)
                visualize_predictions(xh, kp_h, gt, f'results/visualizations/sample_heatmap_{i}.png')
                visualize_predictions(xh, kp_r, gt, f'results/visualizations/sample_regress_{i}.png')
        print('Saved samples under results/visualizations/')

    elif args.task == 'stages':
        x, _ = ds_h[args.idx]
        x = x.unsqueeze(0).to(device)
        printed = False
        for ep in [1, 5, 15, 30]:
            ck = f'results/ckpts/heatmap_ep{ep}.pth'
            if not os.path.exists(ck):
                printed = True
                continue
            net = HeatmapNet(5).to(device)
            net.load_state_dict(torch.load(ck, map_location=device))
            net.eval()
            with torch.no_grad():
                hm = net(x)[0].cpu().numpy()  # [5,64,64]
            plt.figure(figsize=(10,2))
            for k in range(5):
                plt.subplot(1,5,k+1); plt.imshow(hm[k], cmap='hot'); plt.axis('off'); plt.title(f'kp{k}')
            plt.tight_layout()
            plt.savefig(f'results/visualizations/heatmaps_epoch{ep}_img{args.idx}.png', dpi=150)
            plt.close()
        if printed:
            print('No ckpts found in results/ckpts, skipped missing epochs')
        print('Done stages.')
