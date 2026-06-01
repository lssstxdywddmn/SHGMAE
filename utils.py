import torch as t
import numpy as np
from params import args
import torch.nn.functional as F
import math

def haversine_distance(lat1, lon1, lat2, lon2):
	a = (math.sin(math.radians(lon2 / 2 - lon1 / 2))) ** 2
	b = math.cos(lon2 * math.pi / 180) * math.cos(lon1 * math.pi / 180) * (
		math.sin((lat2 / 2 - lat1 / 2) * math.pi / 180)) ** 2
	L = 2 * 6371.393 * math.asin((a + b) ** 0.5)
	return L

def random_neg(l, r, s):
	t = np.random.randint(l, r)
	while t in s:
		t = np.random.randint(l, r)
	return t
def calc_reg_loss(model):
	ret = 0
	for W in model.parameters():
		ret += W.norm(2).square()
	return ret


def combine_vectors(vectors, index_lists):
	num_classes = len(index_lists)
	dim = vectors.shape[1]
	# 初始化结果矩阵，形状为 (类的数量, 128)
	result = np.zeros((num_classes, dim), dtype=np.float32)

	for i, indices in index_lists.items():
		# 从 vectors 中提取对应索引的行向量
		selected_vectors = vectors[indices].cpu().detach().numpy()
		# 对提取的行向量按列求和
		sum_vector = np.mean(selected_vectors, axis=0)
		# 将求和结果存入结果矩阵的对应行
		result[i] = sum_vector

	return t.from_numpy(result)

def contrast(nodes, allEmbeds, allEmbeds2=None):
	if allEmbeds2 is not None:
		pckEmbeds = allEmbeds[nodes]
		scores = t.log(t.exp(pckEmbeds @ allEmbeds2.T).sum(-1)).mean()
	else:
		uniqNodes = t.unique(nodes)
		pckEmbeds = allEmbeds[uniqNodes]
		scores = t.log(t.exp(pckEmbeds @ allEmbeds.T).sum(-1)).mean()
	return scores

def calc_reward(lastLosses, eps):
	if len(lastLosses) < 3:
		return 1.0
	curDecrease = lastLosses[-2] - lastLosses[-1]
	avgDecrease = 0
	for i in range(len(lastLosses) - 2):
		avgDecrease += lastLosses[i] - lastLosses[i + 1]
	avgDecrease /= len(lastLosses) - 2
	return 1 if curDecrease > avgDecrease else eps

def calc_sigmoid_reward(lastLosses, eps):
	if len(lastLosses) < 3:
		return 1.0
	curDecrease = lastLosses[-2] - lastLosses[-1]
	avgDecrease = 0
	for i in range(len(lastLosses) - 2):
		avgDecrease += lastLosses[i] - lastLosses[i + 1]
	avgDecrease /= len(lastLosses) - 2
	return max(t.sigmoid(curDecrease.detach().cpu() / avgDecrease.detach().cpu()), eps)

def calc_min_reward(lastLosses):
	if len(lastLosses) < 3:
		return 1.0
	curDecrease = lastLosses[-2] - lastLosses[-1]
	avgDecrease = 0
	for i in range(len(lastLosses) - 2):
		avgDecrease += lastLosses[i] - lastLosses[i + 1]
	avgDecrease /= len(lastLosses) - 2
	return min(curDecrease.detach().cpu().numpy() / avgDecrease.detach().cpu().numpy(), 1)

def cross_entropy(seq_out, pos_emb, neg_emb, tar_msk):
	seq_emb = seq_out.view(-1, args.latdim)
	pos_emb = pos_emb.view(-1, args.latdim)
	neg_emb = neg_emb.view(-1, args.latdim)
	pos_scr = t.sum(pos_emb * seq_emb, -1)
	neg_scr = t.sum(neg_emb * seq_emb, -1)
	tar_msk = tar_msk.view(-1).float()
	pos_loss = F.binary_cross_entropy_with_logits(pos_scr, t.ones_like(pos_scr), reduction='none')
	neg_loss = F.binary_cross_entropy_with_logits(neg_scr, t.zeros_like(neg_scr), reduction='none')
	loss = t.sum((pos_loss + neg_loss) * tar_msk) / t.sum(tar_msk)
	return loss

def InfoNCE(view1, view2, temperature: float = 0.15, b_cos: bool = True):
    """
    Args:
        view1: (torch.Tensor - N x D)
        view2: (torch.Tensor - N x D)
        temperature: float
        b_cos (bool)

    Return: Average InfoNCE Loss
    """
    if b_cos:
        view1, view2 = F.normalize(view1, dim=1), F.normalize(view2, dim=1)
    pos_score = (view1 @ view2.T) / temperature
    score = t.diag(F.log_softmax(pos_score, dim=1))
    return -score.mean()