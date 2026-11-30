import math
import numpy as np
import torch
from torch import nn
from tqdm import tqdm
from aggregator import *  # 导入之前讲解过的 LocalAggregator 和 LineConv
from torch.nn import Module, Parameter
import torch.nn.functional as F
from utils import *
import pickle


class SG_DCL_Module(nn.Module):
    """
    序列-结构对比学习模块
    """

    def __init__(self, hidden_dim, temperature=0.2, use_gru=True):
        super().__init__()

        self.tau = temperature
        self.use_gru = use_gru

        if use_gru:
            self.seq_encoder = nn.GRU(
                hidden_dim,
                hidden_dim,
                batch_first=True
            )
        else:
            self.seq_encoder = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    hidden_dim,
                    nhead=2,
                    dim_feedforward=hidden_dim * 2,
                    batch_first=True
                ),
                num_layers=1
            )


        self.alpha = nn.Parameter(torch.tensor(0.5))

    def forward(self, seq_embeddings, graph_session_emb, mask=None):

        batch_size, seq_len, hidden_dim = seq_embeddings.shape
        device = seq_embeddings.device

        if self.use_gru:
            # gru_out: [B, L, D]
            gru_out, _ = self.seq_encoder(seq_embeddings)

            if mask is not None:
                mask = mask.long()


                lengths = torch.sum(mask, dim=1).clamp(min=1)  # [B]


                last_index = lengths - 1  # [B]

                batch_index = torch.arange(batch_size).to(device)


                h_seq = gru_out[batch_index, last_index]  # [B, D]
            else:
                h_seq = gru_out[:, -1, :]

        else:
            seq_out = self.seq_encoder(seq_embeddings)

            if mask is not None:
                mask = mask.long()
                lengths = torch.sum(mask, dim=1).clamp(min=1)
                last_index = lengths - 1
                batch_index = torch.arange(batch_size).to(device)
                h_seq = seq_out[batch_index, last_index]
            else:
                h_seq = seq_out[:, -1, :]

        sim_matrix = torch.matmul(
            F.normalize(h_seq, dim=1),
            F.normalize(graph_session_emb, dim=1).T
        ) / self.tau  # [B, B]

        labels = torch.arange(batch_size).to(device)
        cl_loss = F.cross_entropy(sim_matrix, labels)

        alpha_weight = torch.sigmoid(self.alpha)
        final_session_emb = alpha_weight * graph_session_emb + (1 - alpha_weight) * h_seq

        return final_session_emb, cl_loss, h_seq


# 卷积层
class HyperGraphConv(nn.Module):
    def __init__(self, in_dim, out_dim, num_layers=2):
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(nn.Linear(in_dim, out_dim))
            in_dim = out_dim
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, hyper_adj):
        layer_outputs = []
        current_x = x

        for layer in self.layers:
            # 传播：聚合邻居信息
            current_x = torch.matmul(hyper_adj, current_x)
            current_x = layer(current_x)
            current_x = self.dropout(self.relu(current_x))
            layer_outputs.append(current_x)

        # 多层特征融合
        fused_x = sum(layer_outputs) / len(layer_outputs)
        return fused_x


# 主模型类，负责整合所有组件
class CombineGraph(Module):
    def __init__(self, opt, num_node, n_category, category):
        super(CombineGraph, self).__init__()
        self.opt = opt
        self.batch_size = opt.batch_size
        self.num_node = num_node  # 物品节点的总数
        self.dim = opt.hiddenSize  # 隐藏层特征向量的维度
        self.dropout_local = opt.dropout_local  # 局部特征提取时的 Dropout 比率
        self.dropout_global = opt.dropout_global
        self.hop = opt.n_iter
        self.sample_num = opt.n_sample
        self.print = False

        self.n_category = n_category  # 类别的总数
        self.category = category  # 物品对应的类别列表

        # ==============================
        # 构造 item -> compact category 映射
        # ==============================
        raw_cates = []
        for x in range(1, num_node):
            raw_cates.append(int(category[x]))

        unique_cates = sorted(list(set(raw_cates)))
        cate2idx = {c: i for i, c in enumerate(unique_cates)}

        self.real_n_category = len(unique_cates)

        item_cate_compact = [cate2idx[c] for c in raw_cates]

        self.register_buffer(
            'item_cate_compact',
            torch.LongTensor(item_cate_compact)
        )


        self.LineConv = LineConv(layers=opt.layers, emb_size=self.dim)
        self.local_agg_mix_1 = LocalAggregator(self.dim, self.opt.alpha, dropout=0.0)
        self.hyper_conv = HyperGraphConv(self.dim * 2, self.dim * 2, num_layers=opt.layers)
        self.embedding = nn.Embedding(num_node + n_category - 1, self.dim)
        self.pos = nn.Embedding(200, self.dim)
        self.w_1 = nn.Parameter(torch.Tensor(3 * self.dim, 2 * self.dim))
        self.w_2 = nn.Parameter(torch.Tensor(2 * self.dim, 1))
        self.glu1 = nn.Linear(2 * self.dim, 2 * self.dim)
        self.glu2 = nn.Linear(2 * self.dim, 2 * self.dim, bias=False)
        self.cat_trans_gate = nn.Linear(2 * self.dim, 1)
        self.cat_beta_weight = nn.Parameter(torch.Tensor(1))


        self.cat_prefer_gate = nn.Linear(2 * self.dim, self.dim)

        self.cat_predictor = nn.Sequential(
            nn.Linear(self.dim * 2, self.dim * 2),
            nn.ReLU(),
            nn.Dropout(getattr(opt, 'tcg_dropout', 0.0)),
            nn.Linear(self.dim * 2, self.real_n_category)
        )

        self.cat_score_weight = nn.Parameter(torch.Tensor(1))



        self.hyper_weight = nn.Parameter(torch.Tensor(1))
        self.global_intent_layer = nn.Linear(self.dim * 2, self.dim * 2)


        self.sg_dcl = SG_DCL_Module(
            hidden_dim=self.dim * 2,
            temperature=getattr(opt, 'cl_temperature', 0.2),
            use_gru=getattr(opt, 'use_gru_for_cl', True)
        )

        self.bbb = Parameter(torch.Tensor(1))
        self.ccc = Parameter(torch.Tensor(1))

        self.use_residual = True

        self.leakyrelu = nn.LeakyReLU(opt.alpha)
        self.loss_function = nn.CrossEntropyLoss()

        self.optimizer = torch.optim.Adam(self.parameters(), lr=opt.lr, weight_decay=opt.l2)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=opt.lr_dc_step, gamma=opt.lr_dc)
        self.reset_parameters()

        self.cat_score_weight.data.fill_(-2.0)


        item = []
        for x in range(1, num_node):
            item += [category[x]]
        item = np.asarray(item)
        self.item = trans_to_cuda(torch.Tensor(item).long())


    def reset_parameters(self):
        stdv = 1.0 / math.sqrt(self.dim)
        for weight in self.parameters():
            weight.data.uniform_(-stdv, stdv)

    def compute_scores(self, hidden1_mix, hidden2_mix, mask):
        hidden1 = hidden1_mix
        hidden2 = hidden2_mix

        cat_concat = torch.cat([hidden1, hidden2], dim=-1)
        cat_gate = torch.sigmoid(self.cat_prefer_gate(cat_concat))

        hidden2_gated = cat_gate * hidden2
        hidden = torch.cat([hidden1, hidden2_gated], -1)


        mask = mask.float().unsqueeze(-1)
        batch_size = hidden1.shape[0]
        len = hidden1.shape[1]

        gate_certainty = cat_gate

        cat_pref_conf = torch.sum(gate_certainty * mask, dim=(1, 2))
        cat_pref_conf = cat_pref_conf / (torch.sum(mask, dim=(1, 2)) * self.dim + 1e-8)
        cat_pref_conf = cat_pref_conf.unsqueeze(-1)

        # 1. 加入位置信息
        pos_emb = self.pos.weight[:len]
        pos_emb = pos_emb.unsqueeze(0).repeat(batch_size, 1, 1)


        hyper_adj = torch.matmul(mask, mask.transpose(1, 2))  # (B, L, L) - 共现矩阵
        hyper_adj = hyper_adj / (torch.sum(hyper_adj, dim=-1, keepdim=True) + 1e-8)  # 归一化


        enhanced_hidden = self.hyper_conv(hidden, hyper_adj)


        base_hs = torch.sum(hidden * mask, -2) / (torch.sum(mask, 1) + 1e-8)

        hyper_hs = torch.sum(enhanced_hidden * mask, -2) / (torch.sum(mask, 1) + 1e-8)


        hs = torch.sigmoid(self.hyper_weight) * hyper_hs + (1 - torch.sigmoid(self.hyper_weight)) * base_hs


        hs = self.global_intent_layer(hs)

        hs = hs.unsqueeze(-2).repeat(1, len, 1)


        nh = torch.matmul(torch.cat([pos_emb, hidden], -1), self.w_1)
        nh = torch.tanh(nh)

        nh = torch.sigmoid(self.glu1(nh) + self.glu2(hs))
        beta = torch.matmul(nh, self.w_2)
        beta = beta * mask

        select = torch.sum(beta * hidden, 1)


        b = self.embedding.weight[1:self.num_node]
        item_category = self.embedding(self.item)
        t = torch.cat([b, item_category], -1)

        return select, t, cat_pref_conf


    def forward(self, total_items, total_adj):

        original_embedding = self.embedding(total_items)



        hidden_mix = self.local_agg_mix_1(original_embedding, total_adj)
        hidden_mix = F.dropout(hidden_mix, self.dropout_local, training=self.training)


        if self.use_residual and original_embedding.size() == hidden_mix.size():

            hidden_mix = hidden_mix + original_embedding

        return hidden_mix


def trans_to_cuda(variable):
    if torch.cuda.is_available():
        return variable.cuda()
    else:
        return variable

def trans_to_cpu(variable):
    if torch.cuda.is_available():
        return variable.cpu()
    else:
        return variable


def forward(model, data):

    (items, mask, targets,
     alias_items, alias_category, total_adj, total_items) = data

    N = get_N(total_items)


    alias_items = trans_to_cuda(alias_items).long()
    alias_category = trans_to_cuda(alias_category).long()

    N_seq = alias_category.shape[1]

    total_adj = trans_to_cuda(total_adj).float()[:, :N, :N]
    total_items = trans_to_cuda(total_items).long()[:, :N]

    mask = trans_to_cuda(mask).long()[:, :N_seq]


    A_hat, D_hat = get_overlap(items.cpu().numpy())
    A_hat = trans_to_cuda(torch.Tensor(A_hat))
    D_hat = trans_to_cuda(torch.Tensor(D_hat))


    hidden_mix = model(total_items, total_adj)


    get1_mix = lambda i: hidden_mix[i][alias_items[i]]
    seq_hidden1_mix = torch.stack([get1_mix(i) for i in torch.arange(len(alias_items)).long()])

    get2_mix = lambda i: hidden_mix[i][alias_category[i]]
    seq_hidden2_mix = torch.stack([get2_mix(i) for i in torch.arange(len(alias_category)).long()])


    select, b, cat_pref_conf = model.compute_scores(seq_hidden1_mix, seq_hidden2_mix, mask)

    cl_loss = 0.0
    if model.training:

        seq_embeddings = torch.cat([seq_hidden1_mix, seq_hidden2_mix], dim=-1)


        select, cl_loss, _ = model.sg_dcl(
            seq_embeddings,
            select,
            mask
        )


    select = model.LineConv(select, D_hat, A_hat)


    item_scores = torch.matmul(select, b.transpose(1, 0))

    cat_logits = model.cat_predictor(select)  # [B, C]

    cat_log_prob = F.log_softmax(cat_logits, dim=-1)  # [B, C]

    cat_bias = cat_log_prob - cat_log_prob.mean(dim=-1, keepdim=True)

    cand_cat_idx = model.item_cate_compact.to(item_scores.device)
    cand_cat_idx = cand_cat_idx.unsqueeze(0).expand(item_scores.size(0), -1)

    cand_cat_score = torch.gather(cat_bias, 1, cand_cat_idx)

    pref_conf = cat_pref_conf.to(item_scores.device)  # [B, 1]

    gamma = 0.05 * torch.sigmoid(model.cat_score_weight)

    item_scores = item_scores + gamma * pref_conf.detach() * cand_cat_score.detach()

    targets_cuda = targets.long().to(item_scores.device)
    target_cat = model.item_cate_compact.to(item_scores.device)[targets_cuda - 1]
    target_cat = target_cat.long()

    cat_loss = F.cross_entropy(cat_logits, target_cat)


    return targets, item_scores, cl_loss, cat_loss


# 训练与测试的主循环
def train_test(model, train_data, test_data, writer, epoch, topk):
    # ================= 训练阶段 =================
    model.train()  # 开启训练模式（启用 Dropout 等）
    total_loss = 0.0
    total_cl_loss = 0.0
    # 创建训练数据的 DataLoader，负责分批、打乱数据
    train_loader = torch.utils.data.DataLoader(train_data, num_workers=0, batch_size=model.batch_size,
                                               shuffle=True, pin_memory=True)
    length = len(train_loader)
    cl_weight = getattr(model.opt, 'cl_weight', 0.1)
    cat_weight = getattr(model.opt, 'cat_weight', 0.05)

    for i, data in enumerate(tqdm(train_loader, colour='green', desc=f'Epoch {epoch}', leave=False)):
        model.optimizer.zero_grad()
        targets, item_scores, cl_loss, cat_loss = forward(model, data)
        targets = trans_to_cuda(targets).long()

        rec_loss = model.loss_function(item_scores, targets - 1)

        loss = rec_loss

        loss = loss + cl_weight * cl_loss
        total_cl_loss += cl_loss.item()


        loss = loss + cat_weight * cat_loss

        loss.backward()  # 反向传播，计算梯度
        model.optimizer.step()  # 更新模型参数
        total_loss += loss.item()

        if i % 10 == 0:
            # 记录每10个 batch 的损失到日志（writer）
            writer.add_scalar('loss/train_batch_loss', loss.item(), epoch * length + i)
            if model.use_sg_dcl:
                writer.add_scalar('loss/train_cl_loss', cl_loss.item(), epoch * length + i)

    tqdm.write('\tLoss:\t%.3f' % total_loss)
    if model.use_sg_dcl:
        tqdm.write('\tCL Loss:\t%.3f' % total_cl_loss)

    model.scheduler.step()  # 根据策略调整学习率

    writer.add_scalar('loss/train_loss', total_loss, epoch)

    writer.add_scalar('loss/train_cl_loss_total', total_cl_loss, epoch)

    model.eval()
    test_loader = torch.utils.data.DataLoader(test_data, num_workers=0, batch_size=model.batch_size,
                                              shuffle=False, pin_memory=True)
    hit, mrr = [[] for i in topk], [[] for i in topk]  # 用于存储 Hit@K 和 MRR@K 的结果
    total_loss = 0.0

    for data in tqdm(test_loader, colour='green', desc='Estimating', leave=False):
        targets, item_scores, _, _ = forward(model, data)
        loss = model.loss_function(item_scores, trans_to_cuda(targets).long() - 1)
        total_loss += loss.item()
        targets = targets.numpy()

        # 遍历每一个 K 值（比如 K=10, K=20）
        for index, i in enumerate(topk):
            sub_scores = item_scores.topk(i)[1]  # 取出预测分数最高的前 K 个物品的索引
            sub_scores = trans_to_cpu(sub_scores).detach().numpy()
            # 逐个样本计算指标
            for score, target in zip(sub_scores, targets):
                # Hit@K：真实目标是否在前 K 个推荐里
                hit[index].append(np.isin(target - 1, score))
                # MRR@K：计算倒数排名，如果没推荐对则为0
                if len(np.where(score == target - 1)[0]) == 0:
                    mrr[index].append(0)
                else:
                    mrr[index].append(1 / (np.where(score == target - 1)[0][0] + 1))

    # 计算平均值并转换成百分比，记录到日志
    for index, j in enumerate(topk):
        hit[index] = np.mean(hit[index]) * 100
        mrr[index] = np.mean(mrr[index]) * 100
        writer.add_scalar(f'index/hit@{j}', hit[index], epoch)
        writer.add_scalar(f'index/mrr@{j}', mrr[index], epoch)

    writer.add_scalar('loss/test_loss', total_loss, epoch)
    return hit, mrr
