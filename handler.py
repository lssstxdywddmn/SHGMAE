import math
import pickle
import copy
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch.utils.data as data
import torch.utils.data as dataloader
from utils import *
def neg_sample(item_set, item_size):
    item = np.random.randint(1, item_size)
    while item in item_set:
        item = np.random.randint(1, item_size)
    return item

class DataHandler:
    def __init__(self):
        predir = 'datasets/' + args.data + '/'
        self.poi_node_dict = predir + 'graph_node_id2idx.txt'
        self.global_dis_graph = predir + 'graph_edge2.edgelist'
        self.global_time_graph = predir + 'graph_edge3.edgelist'
        self.trn_file = predir + f'{args.data}.csv'
        self.poi_id2idx_dict = {}
        self.user_id2idx_dict = {}
        self.traj_id2idx_dict = {}

    def load_dict(self):
        train_df = pd.read_csv(self.trn_file)
        self.traj_poi_dict = train_df.groupby('trajectory_id')['POI_id'].apply(list).to_dict()
        # self.traj_poi_dict = {k: v for k, v in self.traj_poi_dict.items() if len(v) > 2}
        self.user_poi_dict = train_df.groupby('user_id')['POI_id'].apply(list).to_dict()
        with open(self.poi_node_dict, 'r', encoding='utf-8') as f:
            for line in f:
                # 使用逗号分隔每一行的内容，并去除两侧的空格
                elements = line.strip().split(',')
                # 确保每行都包含两个元素
                key, value = elements
                if args.data != 'CA':
                    self.poi_id2idx_dict[key] = int(value)
                else:
                    self.poi_id2idx_dict[int(key)] = int(value)
        # User id to index
        user_ids = [str(each) for each in list(set(train_df['user_id'].to_list()))]
        self.user_id2idx_dict = dict(zip(user_ids, range(len(user_ids))))
        traj_ids = [str(each) for each in list(set(train_df['trajectory_id'].to_list()))]
        self.traj_id2idx_dict = dict(zip(traj_ids, range(len(traj_ids))))
        self.transformed_dict = {}
        for user, pois in self.user_poi_dict.items():
            user_idx = self.user_id2idx_dict.get(str(user), -1)  # Get the user index, default to -1 if not found
            poi_indices = [self.poi_id2idx_dict.get(poi, -1) for poi in pois]  # Convert POI IDs to indices
            self.transformed_dict[user_idx] = poi_indices
        # Display the first few entries of the dictionary
        self.transformed_dict1 = {}
        for traj, pois in self.traj_poi_dict.items():
            # traj_idx = traj_id2idx_dict.get(traj, -1)  # Get the trajectory index, default to -1 if not found
            poi_indices = [self.poi_id2idx_dict.get(poi, -1) for poi in pois]  # Convert POI IDs to indices
            self.transformed_dict1[traj] = poi_indices

        args.user = len(self.user_id2idx_dict)
        args.traj = len(self.traj_poi_dict)
        args.item = len(self.poi_id2idx_dict)

    def normalize(self, mat):
        degree = np.array(mat.sum(axis=-1))  # 计算每个顶点的出度(按列求和)
        dInvSqrt = np.reshape(np.power(degree, -0.5),[-1])  # 度数归一化  np.power(degree, -0.5):度数倒数的平方根 np.reshape(*,-1)，将列转化为1维数组
        dInvSqrt[np.isinf(dInvSqrt)] = 0.0  # 将数组中的无穷值为0
        dInvSqrtMat = sp.diags(dInvSqrt)  # sp.diags(dInvSqrt)输出一个对角矩阵，对角线上的元素为dInuSqrt数组中的元素
        return mat.dot(dInvSqrtMat).transpose().dot(dInvSqrtMat).tocoo()  # 每一行每一列都×度数归一化对角矩阵归一化

    def make_torch_adj(self, mat):
        mat = (mat + sp.eye(mat.shape[0]))  # 对角元素+1   sp.eye(number):创建一个number×number形状的对角线元素为1其他元素为0的矩阵
        mat = self.normalize(mat)
        idxs = t.from_numpy(np.vstack([mat.row, mat.col]).astype(np.int64))  # 输出是一个[2,*]的tensor，其中第一行是row，第二行是col
        vals = t.from_numpy(mat.data.astype(np.float32))  # 输出是矩阵中的元素
        shape = t.Size(mat.shape)
        return t.sparse.FloatTensor(idxs, vals, shape).to(args.device)

    def make_all_one_adj(self, adj):
        idxs = adj._indices()
        vals = t.ones_like(adj._values())
        shape = adj.shape
        return t.sparse.FloatTensor(idxs, vals, shape).to(args.device)

    def load_h_adj(self):
        #长轨迹超图
        self.H = self.gen_sparse_H(self.transformed_dict, args.item, args.user, args.item + args.user)
        self.H_dok = self.H.todok()
        self.HG = self.gen_HG_from_sparse_H(self.H, "sym")
        coo = self.HG.tocoo()
        values = coo.data
        indices = np.vstack((coo.row, coo.col))
        i = t.LongTensor(indices)
        v = t.FloatTensor(values)
        shape = coo.shape
        self.HG = t.sparse.FloatTensor(i, v, t.Size(shape)).to(args.device)
        #短轨迹超图
        self.H1, self.user_sess_ids = self.gen_traj_sparse_H(self.transformed_dict1, args.item, args.traj, args.item + args.traj, self.user_id2idx_dict)
        self.HG1 = self.gen_HG_from_sparse_H(self.H1, "sym")
        coo1 = self.HG1.tocoo()
        values1 = coo1.data
        indices1 = np.vstack((coo1.row, coo1.col))
        i1 = t.LongTensor(indices1)
        v1 = t.FloatTensor(values1)
        shape1 = coo1.shape
        self.HG1 = t.sparse.FloatTensor(i1, v1, t.Size(shape1)).to(args.device)
        return self.H, self.HG, self.H1, self.HG1
    def load_adj(self, filename):
        rows = []
        cols = []
        data = []
        with open(filename, 'r', encoding='utf-8') as f:
            for line in f:
                elements = line.strip().split()
                row, col, weight = map(float, elements)
                rows.append(row)
                cols.append(col)
                data.append(weight)
        # 构建 COO 格式的稀疏矩阵
        coo_matrix = sp.coo_matrix((data, (rows, cols)), shape=(args.item, args.item))
        return coo_matrix
    def load_seq(self, filename):
        data_df = pd.read_csv(filename)
        users = list(set(data_df['user_id'].to_list()))
        dataset = {}
        for u in users:
            user_df = data_df[data_df['user_id'] == u]
            dataset[self.user_id2idx_dict[str(u)]] = []
            for _, row in user_df.iterrows():
                poi = row['POI_id']
                dataset[self.user_id2idx_dict[str(u)]].append(self.poi_id2idx_dict[poi])
        dataset = {k: v for k, v in dataset.items() if len(v) > 9}
        return dataset

    def load_test_seq(self, filename):
        data_df = pd.read_csv(filename)
        users = list(set(data_df['trajectory_id'].to_list()))
        dataset = {}
        for u in users:
            user_df = data_df[data_df['trajectory_id'] == u]
            if len(user_df) > 5:
                continue
            dataset[self.user_id2idx_dict[str(u.split('_')[0])]] = []
            for _, row in user_df.iterrows():
                poi = row['POI_id']
                dataset[self.user_id2idx_dict[str(u.split('_')[0])]].append(self.poi_id2idx_dict[poi])
        # dataset = {k: v for k, v in dataset.items() if len(v) > 9}
        return dataset

    def load_data(self):
        self.load_dict()
        # if args.just_test:
        #     datasets = self.load_test_seq(self.trn_file)
        # else:
        datasets = self.load_seq(self.trn_file)

        seq = {k: v[:-2] for k, v in datasets.items()}
        tst = {k: v for k, v in datasets.items()}
        neg = {k: [random_neg(1, args.item, set(v)) for _ in range(args.max_seq_len - 1)] for k, v in datasets.items()}
        self.H, self.HG, self.H1, self.HG1 = self.load_h_adj()
        self.HG_1 = self.make_all_one_adj(self.HG)
        trn_data = SeqRecTrnDataset(seq)
        tst_data = SeqRecTstDataset(tst, neg)
        self.trn_loader = dataloader.DataLoader(trn_data, batch_size=args.trn_batch, shuffle=True, num_workers=0)
        self.tst_loader = dataloader.DataLoader(tst_data, batch_size=args.tst_batch, shuffle=False, num_workers=0)

    def gen_sparse_H(self, sessions_dict, num_pois, num_sessions, start_poiID):
        """Generate sparse incidence matrix for hypergraph"""
        H = np.zeros(shape=(args.item, num_sessions))
        sess_idx = 0
        for key, sessions in sessions_dict.items():
            for poiID in sessions:
                new_poiID = poiID
                H[new_poiID, sess_idx] = 1
            sess_idx += 1
        assert sess_idx == num_sessions
        H = sp.csr_matrix(H)
        return H


    def gen_traj_sparse_H(self, sessions_dict, num_pois, num_sessions, start_poiID, user_dict):
        """Generate sparse incidence matrix for hypergraph"""
        user_sess_idx = {}
        H = np.zeros(shape=(num_pois, num_sessions))
        sess_idx = 0
        for key, sessions in sessions_dict.items():
            if user_dict[key.split('_')[0]] not in user_sess_idx.keys():
                user_sess_idx[user_dict[key.split('_')[0]]] = [sess_idx]
            else:
                user_sess_idx[user_dict[key.split('_')[0]]].append(sess_idx)
            for poiID in sessions:
                new_poiID = poiID
                # new_poiID = poiID - start_poiID
                H[new_poiID, sess_idx] = 1
            sess_idx += 1
        assert sess_idx == num_sessions
        H = sp.csr_matrix(H)
        return H, user_sess_idx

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



class SeqRecTrnDataset(data.Dataset):
    def __init__(self, user_seq):
        self.user_seq = user_seq
        self.max_len = args.max_seq_len
        self.user_list = list(user_seq.keys())
        self.user_seqs = list(user_seq.values())

    def sample_data(self, user, items, input_ids, target_pos):
        copied_input_ids = copy.deepcopy(input_ids)
        target_neg = []
        seq_set = set(items)
        for i in range(len(input_ids)):
            target_neg.append(neg_sample(seq_set, args.item))

        pad_len = self.max_len - len(input_ids)
        input_ids  = [0] * pad_len + input_ids
        target_pos = [0] * pad_len + target_pos
        target_neg = [0] * pad_len + target_neg

        input_ids  = input_ids[-self.max_len:]
        target_pos = target_pos[-self.max_len:]
        target_neg = target_neg[-self.max_len:]

        assert len(input_ids)  == self.max_len
        assert len(target_pos) == self.max_len
        assert len(target_neg) == self.max_len

        cur_rec_tensors = (
            t.tensor(user, dtype=t.long),
            t.tensor(input_ids, dtype=t.long),
            t.tensor(target_pos, dtype=t.long),
            t.tensor(target_neg, dtype=t.long),
        )

        return cur_rec_tensors

    def __getitem__(self, index):
        user = self.user_list[index]
        items = self.user_seqs[index]
        input_ids = self.user_seqs[index][:-1]
        target_pos = self.user_seqs[index][1:]
        return self.sample_data(user, items, input_ids, target_pos)

    def __len__(self):
        return len(self.user_seq)

class SeqRecTstDataset(data.Dataset):
    def __init__(self, user_seq, neg_samples):
        self.user_seq = user_seq
        self.user_neg = neg_samples
        self.max_len = args.max_seq_len  # 50
        self.user_list = list(user_seq.keys())
        self.user_seqs = list(user_seq.values())
        self.user_neg = list(neg_samples.values())

    def sample_data(self, user, neg, items, input_ids, answer):
        copied_input_ids = copy.deepcopy(input_ids)
        pad_len = self.max_len - len(input_ids)
        input_ids = [0] * pad_len + input_ids
        input_ids = input_ids[-self.max_len:]  # 填充序列
        assert len(input_ids) == self.max_len
        cur_rec_tensors = (
            t.tensor(user, dtype=t.long),
            t.tensor(input_ids, dtype=t.long),
            t.tensor(answer, dtype=t.long),
            t.tensor(neg, dtype=t.long)
        )
        return cur_rec_tensors

    def __getitem__(self, index):
        user = self.user_list[index]
        items = self.user_seqs[index]
        input_ids = self.user_seqs[index][:-1]
        answer = [self.user_seqs[index][-1]]
        neg = self.user_neg[index]
        return self.sample_data(user, neg, items, input_ids, answer)

    def __len__(self):
        return len(self.user_seq)

