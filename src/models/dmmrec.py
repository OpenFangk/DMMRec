# coding: utf-8

import os
import math
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.abstract_recommender import GeneralRecommender
from common.loss import BPRLoss, EmbLoss


class DMMRec(GeneralRecommender):
    def __init__(self, config, dataset):
        super(DMMRec, self).__init__(config, dataset)

        self.embedding_dim = config['embedding_size']
        self.feat_embed_dim = config['feat_embed_dim']
        self.n_ii_layers = config['n_mm_layers']
        self.n_ui_layers = config['n_ui_layers']
        self.knn_k = config['knn_k']
        self.mm_image_weight = config['mm_image_weight']

        self.n_nodes = self.n_users + self.n_items

        self.reg_weight = config['reg_weight']

        self.hete_weight = config['hete_weight']
        self.homo_weight = config['homo_weight']
        self.num_prototypes = config['num_prototypes']
        self.gmm_em_iters = config['gmm_em_iters']
        self.student_t_dof = config['student_t_dof']
        self.ot_num_iters = config['ot_num_iters']

        self.orth_weight = config["orth_weight"]
        self.align_user = True if config['align_user'] is None else bool(config['align_user'])
        self.align_item = True if config['align_item'] is None else bool(config['align_item'])

        self.interaction_matrix = dataset.inter_matrix(form='coo').astype(np.float32)
        self.mm_adj = None
        self.ui_adj = self.get_norm_adj_mat().to(self.device)

        # embeddings
        self.user_id_embedding = nn.Embedding(self.n_users, self.embedding_dim).to(self.device)
        self.user_v_embedding = nn.Embedding(self.n_users, self.embedding_dim).to(self.device)
        self.user_t_embedding = nn.Embedding(self.n_users, self.embedding_dim).to(self.device)
        self.item_id_embedding = nn.Embedding(self.n_items, self.embedding_dim).to(self.device)
        torch.nn.init.xavier_uniform_(self.user_id_embedding.weight)
        torch.nn.init.xavier_uniform_(self.user_v_embedding.weight)
        torch.nn.init.xavier_uniform_(self.user_t_embedding.weight)
        torch.nn.init.xavier_uniform_(self.item_id_embedding.weight)

        # common embedding projection
        self.user_common_mlp = nn.Sequential(nn.Linear(self.embedding_dim, self.embedding_dim), nn.Tanh(), nn.Linear(self.embedding_dim, self.embedding_dim))
        self.item_common_mlp = nn.Sequential(nn.Linear(self.embedding_dim, self.embedding_dim), nn.Tanh(), nn.Linear(self.embedding_dim, self.embedding_dim))

        # concat weight
        self.weight_u = nn.Parameter(nn.init.xavier_normal_(torch.tensor(np.random.randn(self.n_users, 3, 1), dtype=torch.float32, requires_grad=True)))

        # load pre-trained features
        if self.v_feat is not None:
            self.image_embedding = nn.Embedding.from_pretrained(self.v_feat, freeze=False)
            self.item_v_trs = nn.Linear(self.v_feat.shape[1], self.feat_embed_dim)
        if self.t_feat is not None:
            self.text_embedding = nn.Embedding.from_pretrained(self.t_feat, freeze=False)
            self.item_t_trs = nn.Linear(self.t_feat.shape[1], self.feat_embed_dim)

        # load item-item graph for multi-modal features
        dataset_path = os.path.abspath(config['data_path'] + config['dataset'])
        mm_adj_file = os.path.join(dataset_path, 'mm_adj_{}.pt'.format(self.knn_k))
        if os.path.exists(mm_adj_file):
            self.mm_adj = torch.load(mm_adj_file, map_location=self.device)
        else:
            if self.v_feat is not None:
                indices, image_adj = self.get_knn_adj_mat(self.image_embedding.weight.detach())
                self.mm_adj = image_adj
            if self.t_feat is not None:
                indices, text_adj = self.get_knn_adj_mat(self.text_embedding.weight.detach())
                self.mm_adj = text_adj
            if self.v_feat is not None and self.t_feat is not None:
                self.mm_adj = self.mm_image_weight * image_adj + (1.0 - self.mm_image_weight) * text_adj
                del text_adj
                del image_adj
            torch.save(self.mm_adj.cpu(), mm_adj_file)
        if self.mm_adj.is_sparse:
            self.mm_adj = self.mm_adj.coalesce()
        self.mm_adj = self.mm_adj.to(self.device)

        self.bpr_loss = BPRLoss()
        self.reg_loss = EmbLoss()

    def get_knn_adj_mat(self, mm_embeddings):
        context_norm = mm_embeddings.div(torch.norm(mm_embeddings, p=2, dim=-1, keepdim=True))
        sim = torch.mm(context_norm, context_norm.transpose(1, 0))
        _, knn_ind = torch.topk(sim, self.knn_k, dim=-1)
        adj_size = sim.size()
        del sim
        # construct sparse adj
        indices0 = torch.arange(knn_ind.shape[0]).to(self.device)
        indices0 = torch.unsqueeze(indices0, 1)
        indices0 = indices0.expand(-1, self.knn_k)
        indices = torch.stack((torch.flatten(indices0), torch.flatten(knn_ind)), 0)
        # norm
        return indices, self.compute_normalized_laplacian(indices, adj_size)

    def compute_normalized_laplacian(self, indices, adj_size):
        values = torch.ones(indices.size(1), dtype=torch.float32, device=indices.device)
        adj = torch.sparse_coo_tensor(indices, values, adj_size, device=indices.device).coalesce()
        row_sum = 1e-7 + torch.sparse.sum(adj, -1).to_dense()
        r_inv_sqrt = torch.pow(row_sum, -0.5)
        rows_inv_sqrt = r_inv_sqrt[indices[0]]
        cols_inv_sqrt = r_inv_sqrt[indices[1]]
        values = rows_inv_sqrt * cols_inv_sqrt
        return torch.sparse_coo_tensor(indices, values, adj_size, device=indices.device).coalesce()

    def pre_epoch_processing(self):
        pass

    def get_norm_adj_mat(self):
        A = sp.dok_matrix((self.n_users + self.n_items, self.n_users + self.n_items), dtype=np.float32)
        inter_M = self.interaction_matrix
        inter_M_t = self.interaction_matrix.transpose()
        data_dict = dict(zip(zip(inter_M.row, inter_M.col + self.n_users), [1] * inter_M.nnz))
        data_dict.update(dict(zip(zip(inter_M_t.row + self.n_users, inter_M_t.col), [1] * inter_M_t.nnz)))
        A._update(data_dict)
        # norm adj matrix
        sumArr = (A > 0).sum(axis=1)
        # add epsilon to avoid Devide by zero Warning
        diag = np.array(sumArr.flatten())[0] + 1e-7
        diag = np.power(diag, -0.5)
        D = sp.diags(diag)
        L = D * A * D
        # covert norm_adj matrix to tensor
        L = sp.coo_matrix(L)
        row = L.row
        col = L.col
        i = torch.LongTensor(np.array([row, col]))
        data = torch.FloatTensor(L.data)

        return torch.sparse_coo_tensor(i, data, torch.Size((self.n_nodes, self.n_nodes))).coalesce()

    def aggregate_embeddings(self,embedding1, embedding2, adj, n_layers):
        embeddings = torch.cat((embedding1, embedding2), dim=0)
        embeddings = F.normalize(embeddings, p=2, dim=1)
        all_embeddings = [embeddings]
        for _ in range(n_layers):
            embeddings = torch.sparse.mm(adj, embeddings)
            all_embeddings.append(embeddings)
        all_embeddings = torch.stack(all_embeddings, dim=1)
        all_embeddings = torch.sum(all_embeddings, dim=1)
        user_agg_embeddings, item_agg_embeddings = torch.split(all_embeddings, [self.n_users, self.n_items], dim=0)
        return user_agg_embeddings, item_agg_embeddings

    def buildItemGraph(self, h):
        for i in range(self.n_ii_layers):
            h = torch.sparse.mm(self.mm_adj, h)
        return h

    def _student_t_log_prob(self, x, pi, mu, scale):
        dof = torch.as_tensor(self.student_t_dof, device=x.device, dtype=x.dtype)
        diff = x.unsqueeze(1) - mu.unsqueeze(0)
        mahalanobis = (diff.pow(2) / scale.unsqueeze(0)).sum(dim=2)
        log_det = scale.log().sum(dim=1).unsqueeze(0)
        log_norm = torch.lgamma((dof + x.size(1)) / 2.0) - torch.lgamma(dof / 2.0) - 0.5 * (x.size(1) * torch.log(dof * math.pi) + log_det)
        return pi.clamp_min(1e-8).log().unsqueeze(0) + log_norm - 0.5 * (dof + x.size(1)) * torch.log1p(mahalanobis / dof)

    def _fit_student_t_em(self, x):
        batch_size, dim = x.shape
        dof = torch.as_tensor(self.student_t_dof, device=x.device, dtype=x.dtype)
        if batch_size >= self.num_prototypes:
            indices = torch.linspace(0, batch_size - 1, steps=self.num_prototypes, device=x.device).round().long()
            mu = x.index_select(0, indices)
        else:
            repeat = math.ceil(self.num_prototypes / batch_size)
            mu = x.repeat(repeat, 1)[:self.num_prototypes]

        scale = x.var(dim=0, unbiased=False).clamp_min(1e-4)
        scale = scale.unsqueeze(0).expand(self.num_prototypes, dim).clone()
        pi = torch.full((self.num_prototypes,), 1.0 / self.num_prototypes, device=x.device, dtype=x.dtype)
        for _ in range(self.gmm_em_iters):
            gamma = F.softmax(self._student_t_log_prob(x, pi, mu, scale), dim=1)
            diff = x.unsqueeze(1) - mu.unsqueeze(0)
            mahalanobis = (diff.pow(2) / scale.unsqueeze(0)).sum(dim=2)
            latent_weight = (dof + dim) / (dof + mahalanobis)
            nk = gamma.sum(dim=0).clamp_min(1e-6)
            pi = nk / x.size(0)
            weighted_gamma = gamma * latent_weight
            weighted_nk = weighted_gamma.sum(dim=0).clamp_min(1e-6)
            mu = weighted_gamma.transpose(0, 1).matmul(x) / weighted_nk.unsqueeze(1)
            diff = x.unsqueeze(1) - mu.unsqueeze(0)
            scale = (weighted_gamma.unsqueeze(2) * diff.pow(2)).sum(dim=0) / nk.unsqueeze(1)
            scale = scale.clamp_min(1e-4)
        gamma = F.softmax(self._student_t_log_prob(x, pi, mu, scale), dim=1)
        return {"pi": pi, "mu": mu, "scale": scale, "posterior": gamma}

    def _gaussian_log_prob(self, x, pi, mu, scale):
        # Use the full diagonal Gaussian log density to compute component responsibilities.
        diff = x.unsqueeze(1) - mu.unsqueeze(0)
        mahalanobis = (diff.pow(2) / scale.unsqueeze(0)).sum(dim=2)
        log_det = scale.log().sum(dim=1).unsqueeze(0)
        log_norm = -0.5 * (x.size(1) * math.log(2.0 * math.pi) + log_det)
        return pi.clamp_min(1e-8).log().unsqueeze(0) + log_norm - 0.5 * mahalanobis

    def _fit_gaussian_em(self, x):
        # User and item mixtures use the same component count, initialization, and number of EM iterations.
        batch_size, dim = x.shape
        if batch_size >= self.num_prototypes:
            indices = torch.linspace(0, batch_size - 1, steps=self.num_prototypes, device=x.device).round().long()
            mu = x.index_select(0, indices)
        else:
            repeat = math.ceil(self.num_prototypes / batch_size)
            mu = x.repeat(repeat, 1)[:self.num_prototypes]

        scale = x.var(dim=0, unbiased=False).clamp_min(1e-4)
        scale = scale.unsqueeze(0).expand(self.num_prototypes, dim).clone()
        pi = torch.full((self.num_prototypes,), 1.0 / self.num_prototypes, device=x.device, dtype=x.dtype)
        for _ in range(self.gmm_em_iters):
            gamma = F.softmax(self._gaussian_log_prob(x, pi, mu, scale), dim=1)
            nk = gamma.sum(dim=0).clamp_min(1e-6)
            pi = nk / batch_size
            mu = gamma.transpose(0, 1).matmul(x) / nk.unsqueeze(1)
            diff = x.unsqueeze(1) - mu.unsqueeze(0)
            scale = (gamma.unsqueeze(2) * diff.pow(2)).sum(dim=0) / nk.unsqueeze(1)
            scale = scale.clamp_min(1e-4)
        gamma = F.softmax(self._gaussian_log_prob(x, pi, mu, scale), dim=1)
        return {"pi": pi, "mu": mu, "scale": scale, "posterior": gamma}

    def _gaussian_cost(self, mu1, scale1, mu2, scale2):
        # Average the squared 2-Wasserstein distance between diagonal Gaussians over embedding dimensions.
        diff = mu1.unsqueeze(1) - mu2.unsqueeze(0)
        mean_cost = torch.mean(diff.pow(2), dim=2)
        cov_cost = scale1.unsqueeze(1) + scale2.unsqueeze(0) - 2.0 * torch.sqrt(scale1.unsqueeze(1) * scale2.unsqueeze(0) + 1e-8)
        return mean_cost + torch.mean(cov_cost, dim=2)

    def _student_t_cost(self, mu1, scale1, mu2, scale2):
        dof = torch.as_tensor(self.student_t_dof, device=mu1.device, dtype=mu1.dtype)
        covariance1 = scale1 * dof / (dof - 2.0)
        covariance2 = scale2 * dof / (dof - 2.0)
        diff = mu1.unsqueeze(1) - mu2.unsqueeze(0)
        mean_cost = torch.mean(diff.pow(2), dim=2)
        cov_cost = (covariance1.unsqueeze(1) + covariance2.unsqueeze(0) - 2.0 * torch.sqrt(covariance1.unsqueeze(1) * covariance2.unsqueeze(0) + 1e-8))
        cov_cost = torch.mean(cov_cost, dim=2)
        return mean_cost + cov_cost

    def compute_item_hetero_loss(self, s_g, s_v, s_t):
        # Fit a separate Student's t mixture to each of the three item modalities.
        g_g, g_v, g_t = self._fit_student_t_em(s_g), self._fit_student_t_em(s_v), self._fit_student_t_em(s_t)
        nu_g, nu_v, nu_t = g_g["posterior"].mean(dim=0), g_v["posterior"].mean(dim=0), g_t["posterior"].mean(dim=0)
        nu_g, nu_v, nu_t = nu_g / nu_g.sum().clamp_min(1e-8), nu_v / nu_v.sum().clamp_min(1e-8), nu_t / nu_t.sum().clamp_min(1e-8)
        cost_gv = self._student_t_cost(g_g["mu"], g_g["scale"], g_v["mu"], g_v["scale"])
        cost_gt = self._student_t_cost(g_g["mu"], g_g["scale"], g_t["mu"], g_t["scale"])
        cost_vt = self._student_t_cost(g_v["mu"], g_v["scale"], g_t["mu"], g_t["scale"])
        joint_cost = cost_gv.unsqueeze(2) + cost_gt.unsqueeze(1) + cost_vt.unsqueeze(0)

        k = joint_cost.size(0)
        kernel = torch.exp(-joint_cost / max(0.1, 1e-6)).clamp_min(1e-30)
        u = torch.ones(k, device=joint_cost.device, dtype=joint_cost.dtype)
        v = torch.ones_like(u)
        w = torch.ones_like(u)

        for _ in range(self.ot_num_iters):
            u = nu_g / (torch.sum(kernel * v.view(1, k, 1) * w.view(1, 1, k), dim=(1, 2)) + 1e-8)
            v = nu_v / (torch.sum(kernel * u.view(k, 1, 1) * w.view(1, 1, k), dim=(0, 2)) + 1e-8)
            w = nu_t / (torch.sum(kernel * u.view(k, 1, 1) * v.view(1, k, 1), dim=(0, 1)) + 1e-8)

        plan = u.view(k, 1, 1) * v.view(1, k, 1) * w.view(1, 1, k) * kernel
        entropy = -1 * (plan * (plan.clamp_min(1e-8).log())).sum()
        ot_loss = (plan * joint_cost).sum() - 0.1 * entropy
        return ot_loss

    def compute_user_hetero_loss(self, s_g, s_v, s_t):
        # Fit a separate diagonal Gaussian mixture to each of the three user modalities.
        g_g, g_v, g_t = self._fit_gaussian_em(s_g), self._fit_gaussian_em(s_v), self._fit_gaussian_em(s_t)
        nu_g, nu_v, nu_t = g_g["posterior"].mean(dim=0), g_v["posterior"].mean(dim=0), g_t["posterior"].mean(dim=0)
        nu_g, nu_v, nu_t = nu_g / nu_g.sum().clamp_min(1e-8), nu_v / nu_v.sum().clamp_min(1e-8), nu_t / nu_t.sum().clamp_min(1e-8)
        cost_gv = self._gaussian_cost(g_g["mu"], g_g["scale"], g_v["mu"], g_v["scale"])
        cost_gt = self._gaussian_cost(g_g["mu"], g_g["scale"], g_t["mu"], g_t["scale"])
        cost_vt = self._gaussian_cost(g_v["mu"], g_v["scale"], g_t["mu"], g_t["scale"])
        joint_cost = cost_gv.unsqueeze(2) + cost_gt.unsqueeze(1) + cost_vt.unsqueeze(0)

        k = joint_cost.size(0)
        kernel = torch.exp(-joint_cost / max(0.1, 1e-6)).clamp_min(1e-30)
        u = torch.ones(k, device=joint_cost.device, dtype=joint_cost.dtype)
        v = torch.ones_like(u)
        w = torch.ones_like(u)

        for _ in range(self.ot_num_iters):
            u = nu_g / (torch.sum(kernel * v.view(1, k, 1) * w.view(1, 1, k), dim=(1, 2)) + 1e-8)
            v = nu_v / (torch.sum(kernel * u.view(k, 1, 1) * w.view(1, 1, k), dim=(0, 2)) + 1e-8)
            w = nu_t / (torch.sum(kernel * u.view(k, 1, 1) * v.view(1, k, 1), dim=(0, 1)) + 1e-8)

        plan = u.view(k, 1, 1) * v.view(1, k, 1) * w.view(1, 1, k) * kernel
        entropy = -1 * (plan * plan.clamp_min(1e-8).log()).sum()
        return (plan * joint_cost).sum() - 0.1 * entropy

    def orth_loss(self, com, uni):
        # Orthogonality is evaluated in the original Euclidean representation space.
        com = F.normalize(com, dim=-1)
        uni = F.normalize(uni, dim=-1)
        cross = torch.matmul(com.t(), uni) / com.size(0)
        return torch.sum(cross ** 2)

    def compute_align_loss(self, g_embeddings, v_embeddings, t_embeddings):
        r_embeddings = torch.cat((v_embeddings, t_embeddings), dim=1)
        g_embeddings = torch.cat((g_embeddings, g_embeddings), dim=1)
        v_embeddings = torch.cat((v_embeddings, v_embeddings), dim=1)
        t_embeddings = torch.cat((t_embeddings, t_embeddings), dim=1)

        r_var = torch.var(r_embeddings)
        r_mean = torch.mean(r_embeddings)
        g_var = torch.var(g_embeddings)
        g_mean = torch.mean(g_embeddings)
        v_var = torch.var(v_embeddings)
        v_mean = torch.mean(v_embeddings)
        t_var = torch.var(t_embeddings)
        t_mean = torch.mean(t_embeddings)

        align_loss_g_r = (torch.abs(g_var - r_var) + torch.abs(g_mean - r_mean)).mean()
        align_loss_g_v = (torch.abs(g_var - v_var) + torch.abs(g_mean - v_mean)).mean()
        align_loss_g_t = (torch.abs(g_var - t_var) + torch.abs(g_mean - t_mean)).mean()
        align_loss_r_v = (torch.abs(r_var - v_var) + torch.abs(r_mean - v_mean)).mean()
        align_loss_r_t = (torch.abs(r_var - t_var) + torch.abs(r_mean - t_mean)).mean()
        align_loss_v_t = (torch.abs(v_var - t_var) + torch.abs(v_mean - t_mean)).mean()

        align_loss = align_loss_g_r + align_loss_g_v + align_loss_g_t
        align_loss = align_loss + align_loss_r_v + align_loss_r_t + align_loss_v_t
        return align_loss

    def rebalanced_local_uniform(self, embedding, tau=0.25, eps=1e-12):
        x = torch.nn.functional.normalize(embedding, dim=-1)  # ensure norm=1
        n = x.size(0)
        sim = x @ x.t()
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool, device=x.device), diagonal=1)
        sim_pairs = sim[mask]
        vals = sim_pairs / tau
        maxv = vals.max()
        logsum = (vals - maxv).exp().sum().log() + maxv
        logmean = logsum - torch.log(torch.tensor(sim_pairs.numel(), device=x.device, dtype=logsum.dtype))
        return logmean

    def InforNCE_loss(self, embedding_1, embedding_2, temperature=0.25):
        embedding_1 = torch.nn.functional.normalize(embedding_1)
        embedding_2 = torch.nn.functional.normalize(embedding_2)

        pos_score = (embedding_1 * embedding_2).sum(dim=-1)
        pos_score = torch.exp(pos_score / temperature)

        ttl_score = torch.matmul(embedding_1, embedding_2.transpose(0, 1))
        ttl_score = torch.exp(ttl_score / temperature).sum(dim=1)
        cl_loss = - torch.log(pos_score / ttl_score + 10e-6)
        return torch.mean(cl_loss)

    def forward(self):
        # U-I GCN for id, v, t modalities
        item_v_embedding = self.item_v_trs(self.image_embedding.weight)
        item_t_embedding = self.item_t_trs(self.text_embedding.weight)
        user_v_embeddings, item_v_agg_embeddings = self.aggregate_embeddings(self.user_v_embedding.weight, item_v_embedding, self.ui_adj, self.n_ui_layers)  # [n_users + n_items, d], [n_users, d]
        user_t_embeddings, item_t_agg_embeddings = self.aggregate_embeddings(self.user_t_embedding.weight, item_t_embedding, self.ui_adj, self.n_ui_layers)  # [n_users + n_items, d], [n_users, d]
        user_g_embeddings, item_g_agg_embeddings = self.aggregate_embeddings(self.user_id_embedding.weight, self.item_id_embedding.weight, self.ui_adj, self.n_ui_layers)  # [n_users + n_items, d], [n_users, d]

        # I-I GCN for id, v, t modalities
        item_v_embeddings = self.buildItemGraph(item_v_agg_embeddings) + item_v_agg_embeddings
        item_t_embeddings = self.buildItemGraph(item_t_agg_embeddings) + item_t_agg_embeddings
        item_g_embeddings = self.buildItemGraph(item_g_agg_embeddings) + item_g_agg_embeddings

        # separate common and unique embeddings
        self.user_g_common_embeddings, self.user_v_common_embeddings, self.user_t_common_embeddings = self.user_common_mlp(user_g_embeddings), self.user_common_mlp(user_v_embeddings), self.user_common_mlp(user_t_embeddings)
        self.item_g_common_embeddings, self.item_v_common_embeddings, self.item_t_common_embeddings = self.item_common_mlp(item_g_embeddings), self.item_common_mlp(item_v_embeddings), self.item_common_mlp(item_t_embeddings)

        self.user_g_unique_embeddings, self.user_v_unique_embeddings, self.user_t_unique_embeddings = user_g_embeddings - self.user_g_common_embeddings, user_v_embeddings - self.user_v_common_embeddings, user_t_embeddings - self.user_t_common_embeddings
        self.item_g_unique_embeddings, self.item_v_unique_embeddings, self.item_t_unique_embeddings = item_g_embeddings - self.item_g_common_embeddings, item_v_embeddings - self.item_v_common_embeddings, item_t_embeddings - self.item_t_common_embeddings

        # concat graph, visual, and textual embeddings for final prediction
        self.weight_u.data = F.softmax(self.weight_u, dim=1)
        user_f_embeddings = torch.cat((self.weight_u[:, 0, :] * user_g_embeddings, self.weight_u[:, 1, :] * user_v_embeddings, self.weight_u[:, 2, :] * user_t_embeddings), dim=1)
        item_f_embeddings = torch.cat((item_g_embeddings, item_v_embeddings, item_t_embeddings), dim=1)

        final_f_embedding = torch.cat((user_f_embeddings, item_f_embeddings), dim=0)
        return final_f_embedding

    def calculate_loss(self, interaction):
        users, pos_items, neg_items = interaction[0], interaction[1], interaction[2]  # [B], [B], [B]
        pos_item_nodes = pos_items + self.n_users  # [B], item id -> global node id in [n_users, n_users + n_items)
        neg_item_nodes = neg_items + self.n_users  # [B], item id -> global node id in [n_users, n_users + n_items)

        final_f_embedding = self.forward() # [n_users + n_items, 3d]

        # calculate pos and neg scores
        user_embeddings = final_f_embedding[users]  # [B, 3d]
        pos_item_embeddings = final_f_embedding[pos_item_nodes]  # [B, 3d]
        neg_item_embeddings = final_f_embedding[neg_item_nodes]  # [B, 3d]
        pos_scores = torch.sum(user_embeddings * pos_item_embeddings, dim=1)  # [B]
        neg_scores = torch.sum(user_embeddings * neg_item_embeddings, dim=1)  # [B]

        # bpr loss
        bpr_loss = self.bpr_loss(pos_scores, neg_scores)

        # heterogeneity alignment loss
        user_hete_loss = self.compute_user_hetero_loss(self.user_g_unique_embeddings, self.user_v_unique_embeddings, self.user_t_unique_embeddings) if self.align_user else final_f_embedding.new_zeros(())
        item_hete_loss = self.compute_item_hetero_loss(self.item_g_unique_embeddings, self.item_v_unique_embeddings, self.item_t_unique_embeddings) if self.align_item else final_f_embedding.new_zeros(())
        hete_loss = user_hete_loss + item_hete_loss
        hete_loss = hete_loss / 2.0
        hete_loss = hete_loss * self.hete_weight

        # homogeneity alignment loss
        user_homo_loss = self.compute_align_loss(self.user_g_common_embeddings, self.user_v_common_embeddings, self.user_t_common_embeddings) if self.align_user else final_f_embedding.new_zeros(())
        item_homo_loss = self.compute_align_loss(self.item_g_common_embeddings, self.item_v_common_embeddings, self.item_t_common_embeddings) if self.align_item else final_f_embedding.new_zeros(())
        homo_loss = user_homo_loss + item_homo_loss
        homo_loss = homo_loss / 2.0
        homo_loss = homo_loss * self.homo_weight

        # Apply the alignment flags to the orthogonality terms so either side can be ablated independently.
        user_orth_loss = self.orth_loss(self.user_g_common_embeddings, self.user_g_unique_embeddings) +\
                         self.orth_loss(self.user_v_common_embeddings, self.user_v_unique_embeddings) +\
                         self.orth_loss(self.user_t_common_embeddings, self.user_t_unique_embeddings) \
                         if self.align_user else final_f_embedding.new_zeros(())
        item_orth_loss = self.orth_loss(self.item_g_common_embeddings, self.item_g_unique_embeddings) +\
                         self.orth_loss(self.item_v_common_embeddings, self.item_v_unique_embeddings) +\
                         self.orth_loss(self.item_t_common_embeddings, self.item_t_unique_embeddings) \
                         if self.align_item else final_f_embedding.new_zeros(())
        # Keep the full model's six-term denominator so each active term has the same weight in an ablation.
        orth_loss = (user_orth_loss + item_orth_loss) / 6.0
        orth_loss = orth_loss * self.orth_weight

        # reg loss
        reg_loss = self.reg_weight * self.reg_loss(
            self.user_id_embedding.weight[users],
            self.user_v_embedding.weight[users],
            self.user_t_embedding.weight[users],
            self.item_id_embedding.weight[pos_items],
            self.item_id_embedding.weight[neg_items],
            self.weight_u[users].squeeze(2)
        )

        total_loss = bpr_loss + reg_loss + hete_loss + homo_loss + orth_loss

        # Diagnostic statistics for DecAlign losses.
        return {
            "total_loss": total_loss,
            "bpr_loss": bpr_loss,
            "reg_loss": reg_loss,
            "hete_loss": hete_loss,
            "homo_loss": homo_loss,
            "orth_loss": orth_loss
        }

    def full_sort_predict(self, interaction):
        final_f_embedding = self.forward()
        user_tensor = final_f_embedding[:self.n_users]
        item_tensor = final_f_embedding[self.n_users:]

        temp_user_tensor = user_tensor[interaction[0], :]
        score_matrix = torch.matmul(temp_user_tensor, item_tensor.t())
        return score_matrix
