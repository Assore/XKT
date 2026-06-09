import os

import numpy as np
import torch

from torch.nn import Module, Embedding, LSTM, Linear, Dropout
from torch.nn.functional import one_hot, binary_cross_entropy
from sklearn import metrics
from tqdm import tqdm

class DKT(Module):
    '''
        Args:
            num_q: the total number of the questions(KCs) in the given dataset
            emb_size: the dimension of the embedding vectors in this model
            hidden_size: the dimension of the hidden vectors in this model
    '''
    def __init__(self, num_q, emb_size, hidden_size):
        super().__init__()
        self.num_q = num_q
        self.emb_size = emb_size
        self.hidden_size = hidden_size

        self.interaction_emb = Embedding(self.num_q * 2, self.emb_size)
        self.lstm_layer = LSTM(
            self.emb_size, self.hidden_size, batch_first=True
        )
        self.out_layer = Linear(self.hidden_size, self.num_q)
        self.dropout_layer = Dropout()

    def forward(self, q, r):
        '''
            Args:
                q: the question(KC) sequence with the size of [batch_size, n]
                r: the response sequence with the size of [batch_size, n]

            Returns:
                y: the knowledge level about the all questions(KCs)
        '''
        x = q + self.num_q * r

        h, _ = self.lstm_layer(self.interaction_emb(x))
        y = self.out_layer(h)
        y = self.dropout_layer(y)
        y = torch.sigmoid(y)

        return y
    def pred_model(self,data_loader,ckpt_path):
        with torch.no_grad():
            self.load_state_dict(torch.load(os.path.join(
                ckpt_path, "model.ckpt"
            )))
        y_all=[]
        for data in tqdm(data_loader):
            q, r, qshft, rshft, m = data

            self.eval()

            y = self(q.long(), r.long())

            new_y_list = []

            if y.dim() == 2:
                y = y.unsqueeze(0)

            for i in range(y.shape[0]):
                # 对于每一个样本，使用掩码删除对应的第二维度元素
                masked_y = y[i, m[i], :]

                new_y_list.append(masked_y)

            # 将列表转换为张量


            y_all=y_all+new_y_list
        last_rows=[]
        for tensor in y_all:
            last_rows .append(tensor[-1, :])

        return last_rows

    def train_model(
        self, train_loader, val_loader,test_loader, num_epochs, opt, ckpt_path
    ):
        '''
            Args:
                train_loader: the PyTorch DataLoader instance for training
                test_loader: the PyTorch DataLoader instance for test
                num_epochs: the number of epochs
                opt: the optimization to train this model
                ckpt_path: the path to save this model's parameters
        '''
        aucs = []
        loss_means = []

        max_auc = 0
        flag=0
        for i in range(1, num_epochs + 1):
            loss_mean = []

            for data in tqdm(train_loader):
                q, r, qshft, rshft, m = data

                self.train()

                y = self(q.long(), r.long())
                y = (y * one_hot(qshft.long(), self.num_q)).sum(-1)

                y = torch.masked_select(y, m)
                t = torch.masked_select(rshft, m)

                opt.zero_grad()
                loss = binary_cross_entropy(y, t)
                loss.backward()
                opt.step()

                loss_mean.append(loss.detach().cpu().numpy())

            with torch.no_grad():
                all_y = []
                all_t = []

                for data in tqdm(val_loader):
                    q, r, qshft, rshft, m = data

                    self.eval()

                    y = self(q.long(), r.long())
                    y = (y * one_hot(qshft.long(), self.num_q)).sum(-1)

                    y = torch.masked_select(y, m).detach().cpu()
                    t = torch.masked_select(rshft, m).detach().cpu()

                    # 收集每一轮的预测值和真实标签
                    all_y.append(y.numpy())
                    all_t.append(t.numpy())

                    loss_mean = np.mean(loss_mean)
                    loss_means.append(loss_mean)  # 收集损失均值

                # 循环结束后，统一计算AUC
                all_y = np.concatenate(all_y)
                all_t = np.concatenate(all_t)
                auc = metrics.roc_auc_score(y_true=all_t, y_score=all_y)

                # 输出结果
                print("Epoch: {},   AUC: {},   Loss Mean: {}".format(i, auc, np.mean(loss_means)))

                # 更新模型保存逻辑
                if auc > max_auc:
                    torch.save(
                        self.state_dict(),
                        os.path.join(ckpt_path, "model.ckpt")
                    )
                    max_auc = auc
                    flag = 0
                else:
                    flag += 1

                # 追加AUC到历史记录
                aucs.append(auc)
            if flag >3:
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

                y = self(q.long(), r.long())
                y = (y * one_hot(qshft.long(), self.num_q)).sum(-1)

                y = torch.masked_select(y, m).detach().cpu()
                t = torch.masked_select(rshft, m).detach().cpu()

                # 收集每一轮的预测值和真实标签
                all_y.append(y.numpy())
                all_t.append(t.numpy())

                loss_mean = np.mean(loss_mean)
                loss_means.append(loss_mean)  # 收集损失均值

            # 循环结束后，统一计算AUC
            all_y = np.concatenate(all_y)
            all_t = np.concatenate(all_t)
            auc = metrics.roc_auc_score(y_true=all_t, y_score=all_y)

            # 输出结果
            print("  Test_AUC: {},   Loss Mean: {}".format( auc, np.mean(loss_means)))
        return aucs, loss_means
