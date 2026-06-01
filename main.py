import json
import logging
import os
import sys
import time

import numpy as np
import torch as t
from tqdm import tqdm

from params import args
from handler import *
from model import *
from utils import *

t.manual_seed(args.seed)
np.random.seed(args.seed)


def format_metrics_table(train_res, test_res, epoch):
    """Build a compact aligned metrics table for a single epoch."""
    lines = []
    lines.append(f"{'='*62}")
    lines.append(f"  Epoch {epoch:4d} / {args.epoch}    {'Train':>24s}    {'Test':>24s}")
    lines.append(f"  {'-'*56}")
    train_keys = ['loss', 'loss_main', 'loss_traj_ssl', 'loss_graph_loss', 'loss_reco']
    test_keys = ['hr@5', 'ndcg@5', 'hr@10', 'ndcg@10', 'hr@20', 'ndcg@20']

    for tk in train_keys:
        tv = train_res.get(tk, float('nan'))
        lines.append(f"  {tk:<20s} {tv:>12.4f}")

    lines.append(f"  {'-'*56}")
    for tk in test_keys:
        tv = test_res.get(tk, float('nan'))
        lines.append(f"  {tk:<20s} {tv:>38.4f}")
    lines.append(f"{'='*62}")
    return '\n'.join(lines)


class Coach:
    def __init__(self, handler):
        self.handler = handler
        self.save_dir = args.save_dir

        logging.info(f"Dataset: {args.data}  |  Users: {args.user}  |  Items: {args.item}  |  Traj: {args.traj}")
        logging.info(f"Device: {args.device}  |  LatDim: {args.latdim}  |  Epochs: {args.epoch}  |  Batch: {args.trn_batch}")

        self.best_metrics = {}
        self.best_epoch = {}
        for k in ['hr@5', 'ndcg@5', 'hr@10', 'ndcg@10', 'hr@20', 'ndcg@20']:
            self.best_metrics[k] = 0.0
            self.best_epoch[k] = -1

    def save_metrics_json(self):
        path = os.path.join(self.save_dir, 'metrics.json')
        with open(path, 'w') as f:
            json.dump(self.best_metrics, f, indent=2)
        logging.info(f"Metrics saved to {path}")

    def save_best_model(self, metric_name):
        d = os.path.join(self.save_dir, 'best_models', metric_name.replace('@', '_'))
        os.makedirs(d, exist_ok=True)
        t.save(self.encoder.state_dict(), os.path.join(d, 'encoder.pth'))
        t.save(self.recommender.state_dict(), os.path.join(d, 'recommender.pth'))
        t.save(self.decoder.state_dict(), os.path.join(d, 'decoder.pth'))

    def save_checkpoint(self, epoch):
        d = os.path.join(self.save_dir, 'checkpoints')
        os.makedirs(d, exist_ok=True)
        ckpt = {
            'epoch': epoch,
            'encoder': self.encoder.state_dict(),
            'recommender': self.recommender.state_dict(),
            'decoder': self.decoder.state_dict(),
            'opt': self.opt.state_dict(),
            'opt2': self.opt2.state_dict(),
            'best_metrics': self.best_metrics,
            'best_epoch': self.best_epoch,
        }
        t.save(ckpt, os.path.join(d, f'epoch_{epoch:04d}.pth'))
        # Keep only the 3 most recent checkpoints
        all_ckpts = sorted(os.listdir(d))
        for old in all_ckpts[:-3]:
            os.remove(os.path.join(d, old))

    def load_checkpoint(self, path):
        ckpt = t.load(path, map_location=args.device)
        self.encoder.load_state_dict(ckpt['encoder'])
        self.recommender.load_state_dict(ckpt['recommender'])
        self.decoder.load_state_dict(ckpt['decoder'])
        self.opt.load_state_dict(ckpt['opt'])
        self.opt2.load_state_dict(ckpt['opt2'])
        self.best_metrics = ckpt.get('best_metrics', {})
        self.best_epoch = ckpt.get('best_epoch', {})
        return ckpt['epoch']

    def sample_pos_edges(self, masked_edges):
        return masked_edges[t.randperm(masked_edges.shape[0])[:args.con_batch]]

    def sample_neg_edges(self, pos):
        pos = pos.cpu().numpy()
        n = pos.shape[0]
        neg = np.zeros((n, 2), dtype=np.int64)
        neg[:, 0] = pos[:, 0]
        h_dok = self.handler.H_dok
        for i, u in enumerate(pos[:, 0]):
            while True:
                v_neg = np.random.randint(0, args.user)
                if (int(u), v_neg) not in h_dok:
                    break
            neg[i, 1] = v_neg
        return t.from_numpy(neg).long().to(args.device)

    def run(self):
        self.prepare_model()

        if args.just_test:
            self.load_model()
            reses, _ = self.test_epoch()
            logging.info(f'Test Result: {reses}')
            return

        logging.info('=' * 50)
        logging.info('Training started')
        start_epoch = 0

        # ---- Epoch 0: initial test ----
        logging.info('Running initial evaluation...')
        reses, ego_embs = self.test_epoch()
        for k in self.best_metrics:
            if reses.get(k, 0) >= self.best_metrics[k]:
                self.best_metrics[k] = reses[k]
                self.best_epoch[k] = 0
        logging.info(format_metrics_table({}, reses, 0))

        for ep in range(start_epoch + 1, args.epoch + 1):
            train_res = self.train_epoch(ego_embs, ep)
            reses, ego_embs = self.test_epoch()

            # Track best per metric
            improved = []
            for k in self.best_metrics:
                if reses.get(k, 0) >= self.best_metrics[k]:
                    self.best_metrics[k] = reses[k]
                    self.best_epoch[k] = ep
                    improved.append(k)

            if improved:
                logging.info(f"  New best on: {', '.join(improved)}")

            logging.info(format_metrics_table(train_res, reses, ep))

            # Save best model for the primary metric
            if 'hr@10' in improved:
                self.save_best_model('hr@10')

            # Checkpoint every 5 epochs
            if ep % 5 == 0:
                self.save_checkpoint(ep)

        # ---- Final summary ----
        logging.info('=' * 50)
        logging.info('Training finished.')
        logging.info(f'Best results:')
        for k in ['hr@5', 'ndcg@5', 'hr@10', 'ndcg@10', 'hr@20', 'ndcg@20']:
            logging.info(f"  {k:<10s} = {self.best_metrics[k]:.4f}  (epoch {self.best_epoch[k]})")
        self.save_metrics_json()
        self.save_model()
        logging.info('Final model saved.')

    def save_model(self):
        directory = os.path.join('./params/', f"{args.data}")
        os.makedirs(directory, exist_ok=True)
        t.save(self.encoder.state_dict(), f'./params/{args.data}/encoder_params.pth')
        t.save(self.recommender.state_dict(), f'./params/{args.data}/recommender_params.pth')
        t.save(self.decoder.state_dict(), f'./params/{args.data}/decoder_params.pth')

    def load_model(self):
        self.encoder.load_state_dict(t.load(f'./params/{args.data}/encoder_params.pth'))
        self.recommender.load_state_dict(t.load(f'./params/{args.data}/recommender_params.pth'))
        self.decoder.load_state_dict(t.load(f'./params/{args.data}/decoder_params.pth'))

    def prepare_model(self):
        self.encoder = GCN(1, 3, num_users=args.user, num_traj=args.traj, num_pois=args.item,
                           seq_len=100, emb_dim=args.latdim, num_heads=8, dropout=0.3, device=args.device)
        self.recommender = SASRec().to(args.device)
        self.decoder = Decoder().to(args.device)
        self.masker = RandomMaskSubgraphs()
        self.sampler = LocalGraph()
        self.opt = t.optim.Adam(
            [{"params": self.recommender.parameters()},
             {"params": self.decoder.parameters()}],
            lr=args.lr, weight_decay=0)
        self.opt2 = t.optim.Adam(
            [{"params": self.encoder.parameters()}],
            lr=0.005, weight_decay=0)

    def train_epoch(self, ego_embs, epoch):
        self.encoder.train()
        self.recommender.train()
        self.decoder.train()
        self.masker.train()
        self.sampler.train()

        ep_loss = ep_loss_main = ep_ssl_traj_loss = ep_ssl_graph_loss = ep_reco_loss = 0.0
        trn_loader = self.handler.trn_loader
        steps = max(trn_loader.dataset.__len__() // args.trn_batch, 1)

        pbar = tqdm(enumerate(trn_loader), total=steps, desc=f'Train {epoch:4d}',
                    ncols=100, bar_format='{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]')

        for i, batch_data in pbar:
            if i % args.mask_steps == 0:
                sample_scr, candidates = self.sampler(self.handler.HG_1, ego_embs)
                masked_adj, masked_edg, _ = self.masker(self.handler.H, candidates)

            batch_data = [d.to(args.device) for d in batch_data]
            user, seq, pos, neg = batch_data

            global_poi_emb, local_poi_emb, global_user_emb, local_user_emb = \
                self.encoder(masked_adj, self.handler.H, self.handler.HG1, self.handler.H1, self.handler.user_sess_ids)

            item_emb = global_poi_emb + local_poi_emb
            user_emb = global_user_emb + local_user_emb
            seq_emb = self.recommender(seq, user_emb[user], item_emb)

            tar_msk = pos > 0
            loss_main = cross_entropy(seq_emb, item_emb[pos], item_emb[neg], tar_msk)

            neg_score = t.log(t.exp(global_user_emb[user] @ local_user_emb.T / 0.2).sum(1) + 1e-8).mean()
            neg_score += t.log(t.exp(global_poi_emb[t.unique(seq)] @ local_poi_emb.T / 0.2).sum(1) + 1e-8).mean()
            pos_score = (t.clamp((global_poi_emb[t.unique(seq)] * local_poi_emb[t.unique(seq)]).sum(1) / 0.2, -5.0, 5.0)).mean() + \
                        (t.clamp((global_user_emb[t.unique(user)] * local_user_emb[t.unique(user)]).sum(1) / 0.2, -5.0, 5.0)).mean()

            sslLoss_graph = -pos_score + neg_score
            sslLoss_traj = self.recommender.contrastLoss(global_poi_emb, local_poi_emb, seq)

            sampled_pos = self.sample_pos_edges(masked_edg)
            sampled_neg = self.sample_neg_edges(sampled_pos)
            loss_reco = self.decoder(global_poi_emb, global_user_emb, sampled_pos, sampled_neg)

            loss = args.lambda_main * loss_main + args.lambda_reco * loss_reco + args.lambda_ssl * (sslLoss_graph + sslLoss_traj)

            ep_loss += loss.item()
            ep_loss_main += loss_main.item()
            ep_ssl_traj_loss += sslLoss_traj.item()
            ep_ssl_graph_loss += sslLoss_graph.item()
            ep_reco_loss += loss_reco.item()

            self.opt.zero_grad()
            self.opt2.zero_grad()
            loss.backward()
            self.opt.step()
            self.opt2.step()

            if i % 20 == 0:
                pbar.set_postfix_str(f'loss={loss.item():.4f}')

        return {
            'loss': ep_loss / steps,
            'loss_main': ep_loss_main / steps,
            'loss_traj_ssl': ep_ssl_traj_loss / steps,
            'loss_graph_loss': ep_ssl_graph_loss / steps,
            'loss_reco': ep_reco_loss / steps,
        }

    def test_epoch(self):
        self.encoder.eval()
        self.recommender.eval()
        self.decoder.eval()
        self.masker.eval()
        self.sampler.eval()

        tst_loader = self.handler.tst_loader
        ep_h5 = ep_n5 = ep_h10 = ep_n10 = ep_h20 = ep_n20 = ep_h50 = ep_n50 = 0
        group_h20 = [0] * 4
        group_n20 = [0] * 4
        group_num = [0] * 4
        actual_samples = 0

        with t.no_grad():
            for batch_data in tst_loader:
                batch_data = [d.to(args.device) for d in batch_data]
                batch_size = batch_data[0].size(0)
                user, seq, pos, neg = batch_data

                global_poi_emb, local_poi_emb, global_user_emb, local_user_emb = \
                    self.encoder(self.handler.HG, self.handler.H, self.handler.HG1, self.handler.H1, self.handler.user_sess_ids)
                item_emb = global_poi_emb + local_poi_emb
                user_emb = global_user_emb + local_user_emb
                seq_emb = self.recommender(seq, user_emb[user], item_emb)
                seq_emb = seq_emb[:, -1, :]

                all_ids = t.cat([pos, neg], -1)
                all_emb = item_emb[all_ids]
                all_scr = t.sum(t.unsqueeze(seq_emb, 1) * all_emb, -1)
                seq_len = (seq > 0).cpu().numpy().sum(-1)

                h5, n5, h10, n10, h20, n20, h50, n50, gp_h20, gp_n20, gp_num = \
                    self.calc_res(all_scr.cpu().numpy(), all_ids.cpu().numpy(), pos.cpu().numpy(), seq_len)

                ep_h5 += h5; ep_n5 += n5
                ep_h10 += h10; ep_n10 += n10
                ep_h20 += h20; ep_n20 += n20
                ep_h50 += h50; ep_n50 += n50
                for j in range(4):
                    group_h20[j] += gp_h20[j]
                    group_n20[j] += gp_n20[j]
                    group_num[j] += gp_num[j]
                actual_samples += batch_size

        return {
            'hr@5': ep_h5 / actual_samples,
            'ndcg@5': ep_n5 / actual_samples,
            'hr@10': ep_h10 / actual_samples,
            'ndcg@10': ep_n10 / actual_samples,
            'hr@20': ep_h20 / actual_samples,
            'ndcg@20': ep_n20 / actual_samples,
        }, self.encoder.nodes_embeddings.weight

    def calc_res(self, scores, tst_ids, pos_ids, seq_len):
        group_h20 = [0] * 4
        group_n20 = [0] * 4
        group_num = [0] * 4
        h5 = n5 = h10 = n10 = h20 = n20 = h50 = n50 = 0

        for i in range(len(pos_ids)):
            ids_with_scores = list(zip(tst_ids[i], scores[i]))
            ids_with_scores.sort(key=lambda x: x[1], reverse=True)
            sorted_ids = [x[0] for x in ids_with_scores]

            sl = seq_len[i]
            if sl < 5:
                group_num[0] += 1
            elif sl < 10:
                group_num[1] += 1
            elif sl < 20:
                group_num[2] += 1
            else:
                group_num[3] += 1

            try:
                rank = sorted_ids.index(pos_ids[i])
            except ValueError:
                rank = 999

            if rank < 5:
                h5 += 1
                n5 += np.reciprocal(np.log2(rank + 2))
            if rank < 10:
                h10 += 1
                n10 += np.reciprocal(np.log2(rank + 2))
            if rank < 20:
                if sl < 5:
                    group_h20[0] += 1
                    group_n20[0] += np.reciprocal(np.log2(rank + 2))
                elif sl < 10:
                    group_h20[1] += 1
                    group_n20[1] += np.reciprocal(np.log2(rank + 2))
                elif sl < 20:
                    group_h20[2] += 1
                    group_n20[2] += np.reciprocal(np.log2(rank + 2))
                else:
                    group_h20[3] += 1
                    group_n20[3] += np.reciprocal(np.log2(rank + 2))
                h20 += 1
                n20 += np.reciprocal(np.log2(rank + 2))
            if rank < 50:
                h50 += 1
                n50 += np.reciprocal(np.log2(rank + 2))

        return h5, n5, h10, n10, h20, n20, h50, n50, group_h20, group_n20, group_num


if __name__ == '__main__':
    print('\n' + '=' * 60)
    print('  SHGMAE — Self-supervised HyperGraph Masked AutoEncoder')
    print('=' * 60)

    for h in logging.root.handlers[:]:
        logging.root.removeHandler(h)

    logging_time = time.strftime('%m-%d_%H-%M', time.localtime())
    args.save_dir = os.path.join(args.project, f"{args.data}_{logging_time}")
    os.makedirs(args.save_dir, exist_ok=True)
    print(f"  Save dir: {args.save_dir}\n")

    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s | %(message)s',
                        datefmt='%H:%M:%S',
                        filename=os.path.join(args.save_dir, f'{args.data}.log'))
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter(fmt='%(asctime)s | %(message)s', datefmt='%H:%M:%S'))
    logging.getLogger('').addHandler(console)
    logging.getLogger('matplotlib.font_manager').disabled = True

    logging.info(f'Config: {args}')
    handler = DataHandler()
    handler.load_data()
    logging.info('Data loaded.')

    coach = Coach(handler)
    coach.run()
