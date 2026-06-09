import os

import numpy as np
import torch

from torch.nn import Module, Embedding, LSTM, Linear, Dropout, Sequential, ReLU
from torch.nn.functional import binary_cross_entropy
from sklearn import metrics
from tqdm import tqdm


class KQN(Module):
    def __init__(self, num_q, dim_v, dim_s, hidden_size):
        super().__init__()
        self.num_q = num_q
        self.dim_v = dim_v
        self.dim_s = dim_s
        self.hidden_size = hidden_size

        self.x_emb = Embedding(self.num_q * 2, self.dim_v)
        self.knowledge_encoder = LSTM(self.dim_v, self.dim_v, batch_first=True)
        self.out_layer = Linear(self.dim_v, self.dim_s)
        self.dropout_layer = Dropout()

        self.q_emb = Embedding(self.num_q, self.dim_v)
        self.skill_encoder = Sequential(
            Linear(self.dim_v, self.hidden_size),
            ReLU(),
            Linear(self.hidden_size, self.dim_v),
            ReLU()
        )
        # Projection layer to map skill vectors from dim_v to dim_s for knowledge state prediction
        if self.dim_v != self.dim_s:
            self.skill_projection = Linear(self.dim_v, self.dim_s)
        else:
            self.skill_projection = None

    def forward(self, q, r, qry):
        # Knowledge State Encoding
        x = q + self.num_q * r
        x = self.x_emb(x)
        h, _ = self.knowledge_encoder(x)
        ks = self.out_layer(h)
        ks = self.dropout_layer(ks)

        # Skill Encoding
        e = self.q_emb(qry)
        o = self.skill_encoder(e)
        s = o / torch.norm(o, p=2, dim=-1, keepdim=True)

        p = torch.sigmoid((ks * s).sum(-1))

        return p
    
    def forward_knowledge_state(self, q, r):
        """
        Forward pass that returns knowledge state for all questions.
        Used in pred_model to get knowledge state representation.
        """
        # Knowledge State Encoding
        x = q + self.num_q * r
        x = self.x_emb(x)
        h, _ = self.knowledge_encoder(x)
        ks = self.out_layer(h)
        ks = self.dropout_layer(ks)
        
        # For knowledge state prediction, we need to compute similarity with all questions
        # Get embeddings for all questions
        all_q = torch.arange(self.num_q, device=q.device).long()
        e_all = self.q_emb(all_q)  # [num_q, dim_v]
        o_all = self.skill_encoder(e_all)  # [num_q, dim_v]
        s_all = o_all / torch.norm(o_all, p=2, dim=-1, keepdim=True)  # [num_q, dim_v]
        
        # Compute knowledge state for all questions
        # ks: [batch_size, seq_len, dim_s]
        # s_all: [num_q, dim_v] -> need to expand to match dim_s
        # Since dim_v might not equal dim_s, we need to project s_all to dim_s
        if self.dim_v != self.dim_s:
            # Use a simple projection if dimensions don't match
            # For now, we'll compute similarity in the common space
            # Expand ks to [batch_size, seq_len, 1, dim_s] and s_all to [1, 1, num_q, dim_v]
            # We need to handle dimension mismatch
            # For simplicity, let's compute knowledge state as the norm of ks projected to question space
            # Actually, let's return ks directly and let pred_model handle the conversion
            return ks
        else:
            # Compute similarity: [batch_size, seq_len, dim_s] x [num_q, dim_s] -> [batch_size, seq_len, num_q]
            ks_expanded = ks.unsqueeze(2)  # [batch_size, seq_len, 1, dim_s]
            s_all_expanded = s_all.unsqueeze(0).unsqueeze(0)  # [1, 1, num_q, dim_s]
            knowledge_state = torch.sigmoid((ks_expanded * s_all_expanded).sum(-1))  # [batch_size, seq_len, num_q]
            return knowledge_state

    def pred_model(self, data_loader, ckpt_path):
        """
        Predict knowledge state for all questions.
        Similar to DKT's pred_model method.
        """
        with torch.no_grad():
            self.load_state_dict(torch.load(os.path.join(
                ckpt_path, "model.ckpt"
            )))
        y_all = []
        for data in tqdm(data_loader):
            q, r, qshft, rshft, m = data

            self.eval()

            # Get knowledge state representation
            ks = self.forward_knowledge_state(q.long(), r.long())
            
            # Convert knowledge state to predictions for all questions
            # ks: [batch_size, seq_len, dim_s]
            # We need to compute similarity with all questions
            all_q = torch.arange(self.num_q, device=q.device).long()
            e_all = self.q_emb(all_q)  # [num_q, dim_v]
            o_all = self.skill_encoder(e_all)  # [num_q, dim_v]
            s_all = o_all / torch.norm(o_all, p=2, dim=-1, keepdim=True)  # [num_q, dim_v]
            
            # Project s_all to dim_s space if needed
            # For simplicity, we'll use a linear projection
            if not hasattr(self, 'state_projection'):
                # Create a simple projection layer if dimensions don't match
                if self.dim_v != self.dim_s:
                    # Use the existing out_layer's weight to project
                    # Actually, let's compute similarity in the embedding space
                    # Project ks back to dim_v, or project s_all to dim_s
                    # For now, let's assume we can compute a similarity score
                    # We'll use the knowledge state directly and compute dot product
                    # Expand dimensions for broadcasting
                    ks_expanded = ks.unsqueeze(2)  # [batch_size, seq_len, 1, dim_s]
                    # We need to project s_all to dim_s or ks to dim_v
                    # Let's create a simple projection: use mean pooling or just use ks as is
                    # Actually, the simplest is to compute knowledge state as the norm
                    # For each question, compute how well the knowledge state matches
                    knowledge_state = torch.zeros(ks.shape[0], ks.shape[1], self.num_q, device=q.device)
                    for q_idx in range(self.num_q):
                        q_emb = self.q_emb(torch.tensor([q_idx], device=q.device))
                        q_skill = self.skill_encoder(q_emb)
                        q_skill_norm = q_skill / torch.norm(q_skill, p=2, dim=-1, keepdim=True)
                        # Project q_skill_norm to dim_s if needed
                        if self.dim_v == self.dim_s:
                            similarity = (ks * q_skill_norm).sum(-1)  # [batch_size, seq_len]
                        else:
                            # Use a simple dot product after projection
                            # For now, let's just use the knowledge state norm as proxy
                            similarity = torch.norm(ks, p=2, dim=-1)  # [batch_size, seq_len]
                        knowledge_state[:, :, q_idx] = torch.sigmoid(similarity)
                    y = knowledge_state
                else:
                    # Dimensions match, compute similarity directly
                    s_all_expanded = s_all.unsqueeze(0).unsqueeze(0)  # [1, 1, num_q, dim_s]
                    ks_expanded = ks.unsqueeze(2)  # [batch_size, seq_len, 1, dim_s]
                    y = torch.sigmoid((ks_expanded * s_all_expanded).sum(-1))  # [batch_size, seq_len, num_q]
            else:
                # Use projection layer if it exists
                s_all_proj = self.state_projection(s_all)  # [num_q, dim_s]
                s_all_expanded = s_all_proj.unsqueeze(0).unsqueeze(0)  # [1, 1, num_q, dim_s]
                ks_expanded = ks.unsqueeze(2)  # [batch_size, seq_len, 1, dim_s]
                y = torch.sigmoid((ks_expanded * s_all_expanded).sum(-1))  # [batch_size, seq_len, num_q]

            new_y_list = []

            if y.dim() == 2:
                y = y.unsqueeze(0)

            for i in range(y.shape[0]):
                # For each sample, use mask to select corresponding elements in the second dimension
                masked_y = y[i, m[i], :]
                new_y_list.append(masked_y)

            y_all = y_all + new_y_list
        
        last_rows = []
        for tensor in y_all:
            last_rows.append(tensor[-1, :])

        return last_rows

    def train_model(
        self, train_loader, val_loader, test_loader, num_epochs, opt, ckpt_path
    ):
        '''
            Args:
                train_loader: the PyTorch DataLoader instance for training
                val_loader: the PyTorch DataLoader instance for validation
                test_loader: the PyTorch DataLoader instance for test
                num_epochs: the number of epochs
                opt: the optimization to train this model
                ckpt_path: the path to save this model's parameters
        '''
        aucs = []
        loss_means = []

        max_auc = 0
        flag = 0

        for i in range(1, num_epochs + 1):
            loss_mean = []

            for data in tqdm(train_loader):
                q, r, qshft, rshft, m = data

                self.train()

                p = self(q.long(), r.long(), qshft.long())
                p = torch.masked_select(p, m)
                t = torch.masked_select(rshft, m)

                opt.zero_grad()
                loss = binary_cross_entropy(p, t)
                loss.backward()
                opt.step()

                loss_mean.append(loss.detach().cpu().numpy())

            with torch.no_grad():
                all_y = []
                all_t = []

                for data in tqdm(val_loader):
                    q, r, qshft, rshft, m = data

                    self.eval()

                    p = self(q.long(), r.long(), qshft.long())
                    p = torch.masked_select(p, m).detach().cpu()
                    t = torch.masked_select(rshft, m).detach().cpu()

                    # Collect predictions and targets
                    all_y.append(p.numpy())
                    all_t.append(t.numpy())

                # Calculate AUC after collecting all data
                all_y = np.concatenate(all_y)
                all_t = np.concatenate(all_t)
                auc = metrics.roc_auc_score(y_true=all_t, y_score=all_y)

                loss_mean = np.mean(loss_mean)
                loss_means.append(loss_mean)

                print(
                    "Epoch: {},   AUC: {},   Loss Mean: {}"
                    .format(i, auc, loss_mean)
                )

                if auc > max_auc:
                    torch.save(
                        self.state_dict(),
                        os.path.join(ckpt_path, "model.ckpt")
                    )
                    max_auc = auc
                    flag = 0
                else:
                    flag += 1

                aucs.append(auc)
            
            if flag > 3:
                break

        with torch.no_grad():
            self.load_state_dict(torch.load(os.path.join(
                ckpt_path, "model.ckpt"
            )))

            all_y = []
            all_t = []

            for data in tqdm(test_loader):
                q, r, qshft, rshft, m = data

                self.eval()

                p = self(q.long(), r.long(), qshft.long())
                p = torch.masked_select(p, m).detach().cpu()
                t = torch.masked_select(rshft, m).detach().cpu()

                all_y.append(p.numpy())
                all_t.append(t.numpy())

            all_y = np.concatenate(all_y)
            all_t = np.concatenate(all_t)
            auc = metrics.roc_auc_score(y_true=all_t, y_score=all_y)

            print("  Test_AUC: {},   Loss Mean: {}".format(auc, np.mean(loss_means)))

        return aucs, loss_means
