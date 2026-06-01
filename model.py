import torch
from params import args
from torch import nn
import numpy as np
import math
import time
import torch.nn.functional as F
from utils import combine_vectors
import scipy.sparse as sp
from scipy.sparse import csr_matrix
init = nn.init.xavier_uniform_
uniform_init = nn.init.uniform
def sparse_dropout(x, keep_prob):
    msk = (torch.rand(x._values().size()) + keep_prob).floor().type(torch.bool)
    idx = x._indices()[:, msk]
    val = x._values()[msk]
    return torch.sparse.FloatTensor(idx, val, x.shape).to(args.device)
class NCELoss(nn.Module):
    """
    Eq. (12): L_{NCE}
    """

    def __init__(self, temperature, device):
        super(NCELoss, self).__init__()
        self.device = device
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.temperature = temperature
        self.cossim = nn.CosineSimilarity(dim=-1).to(self.device)

    # #modified based on impl: https://github.com/ae-foster/pytorch-simclr/blob/dc9ac57a35aec5c7d7d5fe6dc070a975f493c1a5/critic.py#L5
    def forward(self, batch_sample_one, batch_sample_two):
        sim12 = torch.matmul(batch_sample_one, batch_sample_two.T) / self.temperature
        labels = torch.arange(sim12.shape[-1], dtype=torch.long, device=sim12.device)
        return self.criterion(sim12, labels)
class HypergraphConvolutionalNetwork(nn.Module):
    """Hypergraph convolutional network"""
    def __init__(self, emb_dim, num_layers, num_users, num_traj, dropout, device):
        super(HypergraphConvolutionalNetwork, self).__init__()
        self.num_layers = num_layers
        self.num_users = num_users
        self.num_traj = num_traj
        self.emb_dim = emb_dim
        self.dropout = dropout
        self.device = device
        self.edge_embedding_layer = nn.Linear(emb_dim, emb_dim).to(self.device)

    def forward(self, x, HG, H, HG1, H1):
        y = x.clone()
        # Compute POI embeddings via hypergraph convolution
        # Aggregate POI embeddings across hypergraph convolution layers
        global_embedding = [x]
        local_embedding = [y]
        for layer in range(self.num_layers):
            x = torch.sparse.mm(HG, x)
            y = torch.sparse.mm(HG1, y)
            global_embedding.append(x)
            local_embedding.append(y)
        global_embedding_tensor = torch.stack(global_embedding)
        local_embedding_tensor = torch.stack(local_embedding)
        final_global_embedding = torch.mean(global_embedding_tensor, dim=0)
        final_local_embedding = torch.mean(local_embedding_tensor, dim=0)
        # Compute user (hyperedge) embeddings
        global_user_embeddings = self.compute_user_embeddings(final_global_embedding, H)
        local_user_embeddings = self.compute_user_embeddings(final_local_embedding, H1)
        return final_global_embedding, final_local_embedding, global_user_embeddings, local_user_embeddings

    def compute_user_embeddings(self, poi_embeddings, H):
        H_coo = H.tocoo().T
        indices = torch.LongTensor(np.vstack((H_coo.row, H_coo.col)))
        values = torch.FloatTensor(H_coo.data)
        shape = H_coo.shape
        # Convert H to PyTorch sparse tensor
        H_tensor = torch.sparse.FloatTensor(indices, values, torch.Size(shape)).to(self.device)
        # Use sparse matrix multiplication for user embeddings
        user_poi_embeddings = torch.sparse.mm(H_tensor, poi_embeddings)
        # Average pooling with division by user neighbor count
        user_counts = H_tensor.to_dense().sum(dim=1, keepdim=True)
        user_counts[user_counts == 0] = 1
        user_embeddings_avg = user_poi_embeddings / user_counts
        user_embeddings = self.edge_embedding_layer(user_embeddings_avg)

        return user_embeddings
class GCN(nn.Module):
    # def __init__(self, ninput, nhid, noutput, dropout):
    """Our proposed Multi-view Spatial-Temporal Enhanced Hypergraph Network (MSTHN)"""

    def __init__(self, num_local_layer, num_global_layer, num_users, num_traj, num_pois, seq_len, emb_dim, num_heads, dropout,
                 device):
        super(GCN, self).__init__()
        self.num_nodes = num_users + num_traj + num_pois + 1
        self.num_users = num_users
        self.num_traj = num_traj
        self.num_pois = num_pois
        self.seq_len = seq_len
        self.emb_dim = emb_dim
        self.padding_idx = num_users + num_pois
        self.device = device


        self.nodes_embeddings = nn.Embedding(self.num_nodes, emb_dim, padding_idx=self.padding_idx).to(device)
        self.pos_embeddings = nn.Embedding(seq_len + 1, emb_dim, padding_idx=0).to(device)
        self.w_1 = nn.Linear(2 * self.emb_dim, self.emb_dim)
        self.w_2 = nn.Parameter(torch.Tensor(self.emb_dim, 1))
        self.glu1 = nn.Linear(self.emb_dim, self.emb_dim)
        self.glu2 = nn.Linear(self.emb_dim, self.emb_dim, bias=False)
        self.global_hyg = HypergraphConvolutionalNetwork(emb_dim, num_global_layer, num_users, self.num_traj, dropout, device)
        self.init_weights()

    def get_ego_embeds(self):
        return self.nodes_embeddings.weight

    def init_weights(self):
        stdv = 1.0 / math.sqrt(self.emb_dim)
        for weight in self.parameters():
            weight.data.uniform_(-stdv, stdv)

    def forward(self, HG, H, HG1, H1, user_sess_idx=None):
        nodes_embeds = self.nodes_embeddings.weight
        global_pois_embs, local_pois_embs, global_user_embed,  local_user_embed = self.global_hyg(
            nodes_embeds[self.num_users + self.num_traj: -1, :], HG, H, HG1, H1)
        if user_sess_idx != None:
            local_user_embed = combine_vectors(local_user_embed, user_sess_idx).to(args.device)
        return global_pois_embs, local_pois_embs, global_user_embed, local_user_embed
class SASRec(nn.Module):
    def __init__(self):
        super(SASRec, self).__init__()
        self.pos_emb = nn.Parameter(init(torch.empty(args.max_seq_len, args.latdim)))
        self.layers = nn.Sequential(*[TransformerLayer() for i in range(args.num_trm_layers)])
        self.LayerNorm = nn.LayerNorm(args.latdim)
        self.fusion = UserTrajectoryAttention(args.latdim, args.latdim, 4)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)
        self.apply(self.init_weights)
        self.tem = args.temp
        self.cf_criterion = NCELoss(self.tem, args.device)

    def get_seq_emb(self, sequence, user_emb, item_emb):
        seq_len = sequence.size(1)
        pos_ids = torch.arange(seq_len, dtype=torch.long, device=sequence.device)
        pos_ids = pos_ids.unsqueeze(0).expand_as(sequence)
        itm_emb = item_emb[sequence]
        pos_emb = self.pos_emb[pos_ids]
        seq_emb = itm_emb + pos_emb
        seq_emb = self.LayerNorm(seq_emb)
        seq_emb = self.dropout(seq_emb)
        # seq_emb = self.fusion(user_emb, seq_emb)
        return seq_emb

    def contrastLoss(self, embeds1, embeds2, nodes):
        pckEmbeds1 = embeds1[nodes]
        pckEmbeds2 = embeds2[nodes]
        cl_emb = torch.cat([pckEmbeds1, pckEmbeds2], dim=0)
        cl_emb_flatten = cl_emb.view(cl_emb.shape[0], -1)
        batch_size = cl_emb.shape[0] // 2
        cl_output_slice = torch.split(cl_emb_flatten, batch_size)
        cl_loss = self.cf_criterion(cl_output_slice[0], cl_output_slice[1])
        return cl_loss

    def forward(self, input_ids, user_emb, item_emb):
        attention_mask = (input_ids > 0).long()
        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2) # torch.int64
        max_len = attention_mask.size(-1)
        attn_shape = (1, max_len, max_len)
        subsequent_mask = torch.triu(torch.ones(attn_shape), diagonal=1) # torch.uint8
        subsequent_mask = (subsequent_mask == 0).unsqueeze(1)
        subsequent_mask = subsequent_mask.long()
        subsequent_mask = subsequent_mask.to(args.device)
        extended_attention_mask = extended_attention_mask * subsequent_mask
        extended_attention_mask = extended_attention_mask.to(dtype=next(self.parameters()).dtype) # fp16 compatibility
        extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0
        seq_embs = [self.get_seq_emb(input_ids, user_emb, item_emb)]
        for trm in self.layers:
            seq_embs.append(trm(seq_embs[-1], extended_attention_mask))
        seq_emb = sum(seq_embs)
        return seq_emb

    def init_weights(self, module):
        if isinstance(module, nn.Linear):
            init(module.weight)
            if module.bias is not None:
                module.bias.data.zero_()
class TransformerLayer(nn.Module):
    def __init__(self):
        super(TransformerLayer, self).__init__()
        self.attention = SelfAttentionLayer()
        self.intermediate = IntermediateLayer()

    def forward(self, hidden_states, attention_mask):
        attention_output = self.attention(hidden_states, attention_mask)
        intermediate_output = self.intermediate(attention_output)
        return intermediate_output
class SelfAttentionLayer(nn.Module):
    def __init__(self):
        super(SelfAttentionLayer, self).__init__()
        self.num_attention_heads = args.num_attention_heads
        self.attention_head_size = int(args.latdim / args.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.query = nn.Linear(args.latdim, self.all_head_size)
        self.key = nn.Linear(args.latdim, self.all_head_size)
        self.value = nn.Linear(args.latdim, self.all_head_size)
        self.attn_dropout = nn.Dropout(args.attention_probs_dropout_prob)
        self.dense = nn.Linear(args.latdim, args.latdim)
        self.LayerNorm = nn.LayerNorm(args.latdim)
        self.out_dropout = nn.Dropout(args.hidden_dropout_prob)
        self.apply(self.init_weights)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, input_tensor, attention_mask):
        mixed_query_layer = self.query(input_tensor)
        mixed_key_layer = self.key(input_tensor)
        mixed_value_layer = self.value(input_tensor)
        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        attention_scores = attention_scores + attention_mask
        attention_probs = nn.Softmax(dim=-1)(attention_scores)
        attention_probs = self.attn_dropout(attention_probs)
        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        hidden_states = self.dense(context_layer)
        hidden_states = self.out_dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states

    def init_weights(self, module):
        if isinstance(module, nn.Linear):
            init(module.weight)
            if module.bias is not None:
                module.bias.data.zero_()
class IntermediateLayer(nn.Module):
    def __init__(self):
        super(IntermediateLayer, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(args.latdim, args.latdim * 4, bias=True),
            nn.GELU(),
            nn.Linear(args.latdim * 4, args.latdim, bias=True),
            nn.Dropout(args.hidden_dropout_prob),
            nn.LayerNorm(args.latdim)
        )

    def forward(self, x):
        return self.layers(x)
class UserTrajectoryAttention(nn.Module):
    def __init__(self, user_dim=128, traj_dim=128, n_heads=4):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = traj_dim // n_heads
        # 多头投影层
        self.Wq = nn.Linear(user_dim, n_heads * self.head_dim)  # 用户向量投影
        self.Wk = nn.Linear(traj_dim, n_heads * self.head_dim)  # 轨迹Key投影
        self.Wv = nn.Linear(traj_dim, n_heads * self.head_dim)  # 轨迹Value投影
        # 输出融合
        self.gate = nn.Sequential(
            nn.Linear(2 * traj_dim, traj_dim),
        )

    def forward(self, user_emb, traj_emb):
        """
        输入:
          user_emb: [batch_size, 128]
          traj_emb: [batch_size, seq_len, 128]
        输出:
          [batch_size, seq_len, 128]
        """
        batch_size, seq_len, _ = traj_emb.shape
        # 投影到多头空间
        Q = self.Wq(user_emb).view(batch_size, 1, self.n_heads, self.head_dim)  # [20,1,4,32]
        K = self.Wk(traj_emb).view(batch_size, seq_len, self.n_heads, self.head_dim)  # [20,200,4,32]
        V = self.Wv(traj_emb).view(batch_size, seq_len, self.n_heads, self.head_dim)
        # 维度调整
        Q = Q.transpose(1, 2)  # [20,4,1,32]
        K = K.transpose(1, 2)  # [20,4,200,32]
        V = V.transpose(1, 2)
        # 计算缩放点积注意力‌:ml-citation{ref="6" data="citationList"}
        attn_scores = torch.matmul(Q, K.transpose(-1, -2)) / (self.head_dim ** 0.5)  # [20,4,1,200]
        attn_weights = torch.softmax(attn_scores, dim=-1)
        context = torch.matmul(attn_weights, V)  # [20,4,1,32]
        # 合并多头输出
        context = context.transpose(1, 2).reshape(batch_size, 1, -1)  # [20,1,128]
        context = context.expand(-1, seq_len, -1)  # [20,200,128]
        # 门控融合原始轨迹与注意力结果‌:ml-citation{ref="6" data="citationList"}
        gate = self.gate(torch.cat([traj_emb, context], dim=-1))  # [20,200,128]
        output = gate * traj_emb + (1 - gate) * context
        return output
class LocalGraph(nn.Module):
    def __init__(self):
        super(LocalGraph, self).__init__()
    def make_noise(self, scores):
        noise = torch.rand(scores.shape).to(args.device)
        noise = -torch.log(-torch.log(noise))
        return scores + noise
    def forward(self, adj, embeds, foo=None):
        embeds = embeds[args.user + args.traj:-1, :]
        order = torch.sparse.sum(adj, dim=-1).to_dense().view([-1, 1])
        fstEmbeds = torch.spmm(adj, embeds) / order.clamp(min=1) - embeds
        fstNum = torch.ones_like(order)
        emb = [fstEmbeds]
        num = [fstNum]
        for i in range(args.mask_depth):
            adj = sparse_dropout(adj, 0.5 ** (i + 1))
            new_order = torch.sparse.sum(adj, dim=-1).to_dense().view([-1, 1])
            emb.append(torch.spmm(adj, emb[-1]) / new_order.clamp(min=1) - emb[-1])
            num.append(torch.ones_like(new_order))
        subgraphEmbeds = sum(emb) / (sum(num) + 1e-8)
        subgraphEmbeds = F.normalize(subgraphEmbeds, p=2)
        embeds = F.normalize(embeds, p=2)
        scores = torch.sum(subgraphEmbeds * embeds, dim=-1)
        scores = self.make_noise(scores)
        _, candidates = torch.topk(scores, args.num_mask_cand)
        return scores, candidates
class RandomMaskSubgraphs(nn.Module):
    def __init__(self):
        super(RandomMaskSubgraphs, self).__init__()

    def gen_HG_from_sparse_H(self, H, conv="sym"):
        """Generate hypergraph with sparse incidence matrix"""
        n_edge = H.shape[1]
        W = sp.eye(n_edge)
        HW = H.dot(W)
        DV = sp.csr_matrix(HW.sum(axis=1)).astype(float)
        DE = sp.csr_matrix(H.sum(axis=0)).astype(float)
        invDE1 = DE.power(-1)
        invDE1_ = sp.diags(invDE1.toarray()[0])
        HT = H.T
        if conv == "sym":
            invDV2 = DV.power(n=-1 / 2)
            invDV2_ = sp.diags(invDV2.toarray()[:, 0])
            HG = invDV2_ * H * W * invDE1_ * HT * invDV2_
        elif conv == "asym":
            invDV1 = DV.power(-1)
            invDV1_ = sp.diags(invDV1.toarray()[:, 0])
            HG = invDV1_ * H * W * invDE1_ * HT
        return HG

    def forward(self, adj, seeds):
        H_coo = adj.tocoo()

        indices_np = np.vstack([H_coo.row, H_coo.col]).astype(np.int64)
        indices = torch.LongTensor(indices_np).to(args.device)
        values = torch.FloatTensor(H_coo.data).to(args.device)
        adj = torch.sparse.FloatTensor(indices, values, torch.Size(H_coo.shape)).to(args.device)

        rows = adj._indices()[0, :]  # POI indices
        cols = adj._indices()[1, :]  # User indices
        masked_rows = []
        masked_cols = []

        poi_seeds = seeds  # seeds from LocalGraph are POI indices
        user_seeds = torch.empty(0, dtype=torch.long, device=args.device)

        for i in range(args.mask_depth):
            idct = torch.zeros(rows.size(0), dtype=torch.bool, device=args.device)
            if len(poi_seeds) > 0:
                idct |= torch.isin(rows, poi_seeds)
            if len(user_seeds) > 0:
                idct |= torch.isin(cols, user_seeds)

            nxtRows = rows[idct]
            nxtCols = cols[idct]
            masked_rows.append(nxtRows.cpu().numpy())
            masked_cols.append(nxtCols.cpu().numpy())

            remaining_mask = ~idct
            rows = rows[remaining_mask]
            cols = cols[remaining_mask]

            nxtPoiSeeds = torch.unique(nxtRows)
            nxtUserSeeds = torch.unique(nxtCols)

            if i != args.mask_depth - 1:
                keep_ratio = 0.5 ** (i + 1)
                if len(nxtPoiSeeds) > 0:
                    cand = torch.randperm(nxtPoiSeeds.size(0), device=args.device)
                    nxtPoiSeeds = nxtPoiSeeds[cand[:int(nxtPoiSeeds.size(0) * keep_ratio)]]
                if len(nxtUserSeeds) > 0:
                    cand = torch.randperm(nxtUserSeeds.size(0), device=args.device)
                    nxtUserSeeds = nxtUserSeeds[cand[:int(nxtUserSeeds.size(0) * keep_ratio)]]

            poi_seeds = nxtPoiSeeds
            user_seeds = nxtUserSeeds

        masked_rows = np.concatenate(masked_rows)
        masked_cols = np.concatenate(masked_cols)
        masked_edge = torch.stack([
            torch.from_numpy(masked_rows).long().to(args.device),
            torch.from_numpy(masked_cols).long().to(args.device)
        ], dim=1)

        rows_np = rows.cpu().numpy()
        cols_np = cols.cpu().numpy()
        data_np = np.ones_like(rows_np)
        scipy_csr = csr_matrix((data_np, (rows_np, cols_np)), shape=adj.shape)

        encoder_adj = self.gen_HG_from_sparse_H(scipy_csr)
        coo = encoder_adj.tocoo()

        indices = np.vstack([coo.row, coo.col]).astype(np.int64)
        i = torch.LongTensor(indices).to(args.device)
        v = torch.FloatTensor(coo.data).to(args.device)
        encoder_adj = torch.sparse.FloatTensor(i, v, torch.Size(coo.shape)).to(args.device)

        return encoder_adj, masked_edge, coo.todok()
class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()
        self.MLP = nn.Sequential(
            # nn.Linear(args.latdim, args.latdim, bias=True),
            # nn.ReLU(),
            nn.Linear(args.latdim, args.latdim // 2, bias=True),
            nn.ReLU(),
            nn.Linear(args.latdim // 2, 1, bias=True),
            nn.Sigmoid(),
        )
        self.apply(self.init_weights)

    def forward(self, poi_emb, user_emb, pos, neg):
        pos_emb = poi_emb[pos[:, 0]] * user_emb[pos[:, 1]]
        neg_emb = poi_emb[neg[:, 0]] * user_emb[neg[:, 1]]
        pos_scr = torch.squeeze(self.MLP(pos_emb))
        neg_scr = torch.squeeze(self.MLP(neg_emb))
        pos_loss = F.binary_cross_entropy(pos_scr + 1e-8, torch.ones_like(pos_scr))
        neg_loss = F.binary_cross_entropy(neg_scr + 1e-8, torch.zeros_like(pos_scr))
        return pos_loss + neg_loss

        # return loss

    def init_weights(self, module):
        if isinstance(module, nn.Linear):
            init(module.weight)
            if module.bias is not None:
                module.bias.data.zero_()

