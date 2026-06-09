import os

import numpy as np
import torch

from torch.nn import Module, Parameter, Embedding, Sequential, Linear, ReLU, \
   LayerNorm, Dropout
import torch.nn as nn
from torch.nn.init import kaiming_normal_
from torch.nn.functional import binary_cross_entropy
from sklearn import metrics
from tqdm import tqdm


class ScaledDotProductAttention(Module):
  def __init__(self):
    super(ScaledDotProductAttention, self).__init__()

  def forward(self, Q, K, V, attn_mask,d_k):
    """
    Q: [batch_size, n_heads, len_q, d_k]
    K: [batch_size, n_heads, len_k, d_k]
    V: [batch_size, n_heads, len_v(=len_k), d_v]
    attn_mask: [batch_size, n_heads, seq_len, seq_len]
    说明：在encoder-decoder的Attention层中len_q(q1,..qt)和len_k(k1,...km)可能不同
    """
    scores = torch.matmul(Q, K.transpose(-1, -2)) / np.sqrt(d_k)  # scores : [batch_size, n_heads, len_q, len_k]
    # mask矩阵填充scores（用-1e9填充scores中与attn_mask中值为1位置相对应的元素）
    scores.masked_fill_(attn_mask, -1e9)  # Fills elements of self tensor with value where mask is True.

    attn = nn.Softmax(dim=-1)(scores)  # 对最后一个维度(v)做softmax
    # scores : [batch_size, n_heads, len_q, len_k] * V: [batch_size, n_heads, len_v(=len_k), d_v]
    context = torch.matmul(attn, V)  # context: [batch_size, n_heads, len_q, d_v]
    # context：[[z1,z2,...],[...]]向量, attn注意力稀疏矩阵（用于可视化的）
    return context, attn


class MultiHeadAttention(nn.Module):
  """这个Attention类可以实现:
  Encoder的Self-Attention
  Decoder的Masked Self-Attention
  Encoder-Decoder的Attention
  """

  def __init__(self,d_model,d_k,d_v,n_heads):
    super(MultiHeadAttention, self).__init__()
    self.d_model=d_model
    self.d_k=d_k
    self.d_v=d_v
    self.n_heads=n_heads
    self.W_Q = nn.Linear(d_model, d_k * n_heads, bias=False)  # q,k必须维度相同，不然无法做点积
    self.W_K = nn.Linear(d_model, d_k * n_heads, bias=False)
    self.W_V = nn.Linear(d_model, d_v * n_heads, bias=False)
    self.fc = nn.Linear(n_heads * d_v, d_model, bias=False)

  def forward(self, input_Q, input_K, input_V, attn_mask):
    """
    input_Q: [batch_size, len_q, d_model]
    input_K: [batch_size, len_k, d_model]
    input_V: [batch_size, len_v(=len_k), d_model]
    attn_mask: [batch_size, seq_len, seq_len]
    """
    residual, batch_size = input_Q, input_Q.size(0)
    # 下面的多头的参数矩阵是放在一起做线性变换的，然后再拆成多个头，这是工程实现的技巧
    # B: batch_size, S:seq_len, D: dim
    # (B, S, D) -proj-> (B, S, D_new) -split-> (B, S, Head, W) -trans-> (B, Head, S, W)
    #           线性变换               拆成多头

    # Q: [batch_size, n_heads, len_q, d_k]
    Q = self.W_Q(input_Q).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
    # K: [batch_size, n_heads, len_k, d_k] # K和V的长度一定相同，维度可以不同
    K = self.W_K(input_K).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
    # V: [batch_size, n_heads, len_v(=len_k), d_v]
    V = self.W_V(input_V).view(batch_size, -1, self.n_heads, self.d_v).transpose(1, 2)

    # 因为是多头，所以mask矩阵要扩充成4维的
    # attn_mask: [batch_size, seq_len, seq_len] -> [batch_size, n_heads, seq_len, seq_len]
    attn_mask = attn_mask.unsqueeze(1).repeat(1, self.n_heads, 1, 1)

    # context: [batch_size, n_heads, len_q, d_v], attn: [batch_size, n_heads, len_q, len_k]
    context, attn = ScaledDotProductAttention()(Q, K, V, attn_mask,self.d_k)
    # 下面将不同头的输出向量拼接在一起
    # context: [batch_size, n_heads, len_q, d_v] -> [batch_size, len_q, n_heads * d_v]
    context = context.transpose(1, 2).reshape(batch_size, -1, self.n_heads * self.d_v)
    # 再做一个projection
    output = self.fc(context)  # [batch_size, len_q, d_model]
    return nn.LayerNorm(self.d_model).to('cuda')(output + residual), attn


def get_attn_subsequence_mask(seq):
  """建议打印出来看看是什么的输出（一目了然）
  seq: [batch_size, tgt_len]
  """
  attn_shape = [seq.size(0), seq.size(1), seq.size(1)]
  # attn_shape: [batch_size, tgt_len, tgt_len]
  subsequence_mask = np.triu(np.ones(attn_shape), k=1)  # 生成一个上三角矩阵
  subsequence_mask = torch.from_numpy(subsequence_mask).byte()
  return subsequence_mask  # [batch_size, tgt_len, tgt_len]

class SAKT_PLUS(Module):
  '''
      This implementation has a reference from: \
      https://pytorch.org/docs/stable/_modules/torch/nn/modules/transformer.html#TransformerEncoderLayer

      Args:
          num_q: the total number of the questions(KCs) in the given dataset
          n: the length of the sequence of the questions or responses
          d: the dimension of the hidden vectors in this model
          num_attn_heads: the number of the attention heads in the \
              multi-head attention module in this model
          dropout: the dropout rate of this model
  '''
  def __init__(self, num_q, n, d, num_attn_heads, dropout):
    super().__init__()
    self.num_q = num_q
    self.n = n
    self.d = d
    self.num_attn_heads = num_attn_heads
    self.dropout = dropout
    self.d_k=128
    self.d_v=128
    self.M = Embedding(self.num_q * 2, self.d)
    self.E = Embedding(self.num_q, d)
    self.P = Parameter(torch.Tensor(self.n, self.d))
    self.l1=Parameter(torch.Tensor(self.n, self.d))


    kaiming_normal_(self.P)

    self.attn = MultiHeadAttention(
      self.d, self.d_k,self.d_v,self.num_attn_heads
    )
    self.attn_dropout = Dropout(self.dropout)
    self.attn_layer_norm = LayerNorm(self.d)

    self.FFN = Sequential(
      Linear(self.d, self.d),
      ReLU(),
      Dropout(self.dropout),
      Linear(self.d, self.d),
      Dropout(self.dropout),
    )
    self.FFN_layer_norm = LayerNorm(self.d)

    self.pred = Linear(self.d, 1)

  def forward(self, q, r, qry):
    '''
        Args:
            q: the question(KC) sequence with the size of [batch_size, n]
            r: the response sequence with the size of [batch_size, n]
            qry: the query sequence with the size of [batch_size, m], \
                where the query is the question(KC) what the user wants \
                to check the knowledge level of

        Returns:
            p: the knowledge level about the query
            attn_weights: the attention weights from the multi-head \
                attention module
    '''
    x = q + self.num_q * r

    M = self.M(x)
    E = self.E(qry)

    P = self.P.unsqueeze(1).permute(1,0,2)

    causal_mask = get_attn_subsequence_mask(M).bool().cuda()

    M = M + P



    S, attn_weights = self.attn(E, M, M, attn_mask=causal_mask)
    S = self.attn_dropout(S)


    S = self.attn_layer_norm(S + M + E)


    F = self.FFN(S)
    F = self.FFN_layer_norm(F + S)


    p = torch.sigmoid(self.pred(F)).squeeze()

    return p, attn_weights

  def train_model(
          self, train_loader, test_loader, num_epochs, opt, ckpt_path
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

    for i in range(1, num_epochs + 1):
      loss_mean = []

      for data in tqdm(train_loader):
        q, r,qshft, rshft, m = data

        self.train()

        p, _ = self(q.long(), r.long(),qshft.long())
        p = torch.masked_select(p, m)
        t = torch.masked_select(rshft, m)

        opt.zero_grad()
        loss = binary_cross_entropy(p, t)
        loss.backward()
        opt.step()

        loss_mean.append(loss.detach().cpu().numpy())

      with torch.no_grad():
        for data in tqdm(test_loader):
          q, r,qshft, rshft, m = data

          self.eval()

          p, _ = self(q.long(), r.long(),qshft.long())
          p = torch.masked_select(p, m).detach().cpu()
          t = torch.masked_select(rshft, m).detach().cpu()

          auc = metrics.roc_auc_score(
            y_true=t.numpy(), y_score=p.numpy()
          )

          loss_mean = np.mean(loss_mean)

          print(
            "Epoch: {},   AUC: {},   Loss Mean: {}"
              .format(i, auc, loss_mean)
          )

          if auc > max_auc:
            torch.save(
              self.state_dict(),
              os.path.join(
                ckpt_path, "model.ckpt"
              )
            )
            max_auc = auc

          aucs.append(auc)
          loss_means.append(loss_mean)

    return aucs, loss_means
