import os
import argparse
import json
import pickle

import torch
import numpy as np

from torch.utils.data import DataLoader, random_split
from torch.optim import SGD, Adam

from data_loaders.assist2009 import ASSIST2009
from data_loaders.assist2015 import ASSIST2015
from data_loaders.algebra2005 import Algebra2005
from data_loaders.statics2011 import Statics2011
from data_loaders.Generation import Generation

from models.dkt import DKT
from models.dkt_plus import DKTPlus
from models.dkvmn import DKVMN
from models.sakt import SAKT
from models.gkt import PAM, MHA
from models.saint import SAINT
from models.SAKT_PLUS import SAKT_PLUS
from models.kqn import KQN
from models.utils import collate_fn
from models.utils import collate_fn_test
from tqdm import tqdm
def main(model_name, dataset_name):
    if not os.path.isdir("ckpts"):
        os.mkdir("ckpts")

    ckpt_path = os.path.join("ckpts", model_name)
    if not os.path.isdir(ckpt_path):
        os.mkdir(ckpt_path)

    ckpt_path = os.path.join(ckpt_path, dataset_name)
    if not os.path.isdir(ckpt_path):
        os.mkdir(ckpt_path)

    with open("config.json") as f:
        config = json.load(f)
        model_config = config[model_name]
        train_config = config["train_config"]

    batch_size = train_config["batch_size"]
    num_epochs = train_config["num_epochs"]
    train_ratio = train_config["train_ratio"]
    learning_rate = train_config["learning_rate"]
    optimizer = train_config["optimizer"]  # can be [sgd, adam]
    seq_len = train_config["seq_len"]

    if dataset_name == "ASSIST2009":
        dataset = ASSIST2009(seq_len)
        dataset_dir = dataset.dataset_dir
    elif dataset_name == "ASSIST2015":
        dataset = ASSIST2015(seq_len)
        dataset_dir = dataset.dataset_dir
    elif dataset_name == "Algebra2005":
        dataset = Algebra2005(seq_len)
        dataset_dir = dataset.dataset_dir
    elif dataset_name == "Statics2011":
        dataset = Statics2011(seq_len)
        dataset_dir = dataset.dataset_dir
    elif dataset_name == "Generation":
        dataset_dir = "datasets/generation/"
        dataset = Generation(seq_len)

    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    with open(os.path.join(ckpt_path, "model_config.json"), "w") as f:
        json.dump(model_config, f, indent=4)
    with open(os.path.join(ckpt_path, "train_config.json"), "w") as f:
        json.dump(train_config, f, indent=4)

    if model_name == "dkt":
        model = DKT(dataset.num_q, **model_config).to(device)
    elif model_name == "dkt+":
        model = DKTPlus(dataset.num_q, **model_config).to(device)
    elif model_name == "dkvmn":
        model = DKVMN(dataset.num_q, **model_config).to(device)
    elif model_name == "sakt":
        model = SAKT(dataset.num_q, **model_config).to(device)
    elif model_name == "gkt":
        if model_config["method"] == "PAM":
            model = PAM(dataset.num_q, **model_config).to(device)
        elif model_config["method"] == "MHA":
            model = MHA(dataset.num_q, **model_config).to(device)
    elif model_name == "saint":
        model = SAINT(dataset.num_q, **model_config).to(device)
    elif model_name == "SAKT_PLUS":
        model = SAKT_PLUS(dataset.num_q, **model_config).to(device)
        model.to(device)
    elif model_name == "kqn":
        model = KQN(dataset.num_q, **model_config).to(device)
    else:
        print("The wrong model name was used...")
        return

    train_size = int(len(dataset) * train_ratio)
    val_size=int(train_size*0.3)
    train_size =train_size-val_size
    test_size = len(dataset) - train_size-val_size
    generator=torch.Generator(device=device)

    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size,val_size, test_size],generator=generator
    )

    if os.path.exists(os.path.join(dataset.dataset_dir, "train_indices.pkl")):
        with open(
            os.path.join(dataset.dataset_dir, "train_indices.pkl"), "rb"
        ) as f:
            train_dataset.indices = pickle.load(f)
        with open(
                os.path.join(dataset.dataset_dir, "val_indices.pkl"), "rb"
        ) as f:
            val_dataset.indices = pickle.load(f)
        with open(
            os.path.join(dataset.dataset_dir, "test_indices.pkl"), "rb"
        ) as f:
            test_dataset.indices = pickle.load(f)
    else:
        with open(
            os.path.join(dataset.dataset_dir, "train_indices.pkl"), "wb"
        ) as f:
            pickle.dump(train_dataset.indices, f)
        with open(
                    os.path.join(dataset.dataset_dir, "val_indices.pkl"), "wb"
            ) as f:
                pickle.dump(val_dataset.indices, f)
        with open(
            os.path.join(dataset.dataset_dir, "test_indices.pkl"), "wb"
        ) as f:
            pickle.dump(test_dataset.indices, f)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn,generator=generator
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn,generator=generator
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn_test,generator=generator
    )

    if optimizer == "sgd":
        opt = SGD(model.parameters(), learning_rate, momentum=0.9)
    elif optimizer == "adam":
        opt = Adam(model.parameters(), learning_rate)

    aucs, loss_means = \
        model.train_model(
            train_loader, val_loader,test_loader, num_epochs, opt,ckpt_path
        )
    knowledge_state=model.pred_model(test_loader,ckpt_path)
    with open('knowledge_state.txt', 'w') as f:
        for row in tqdm(knowledge_state):
            # 将列表转换为以逗号分隔的字符串，并写入文件
            f.write(','.join(map(str, row.tolist())) + '\n')
    knowledge_process(knowledge_state)

    # 加载pkl文件
    with open(os.path.join(dataset_dir, "q2idx.pkl"), "rb") as file:
        data = pickle.load(file)
    # 假设data是列表或字典
    with open('q2idx.txt', 'w',encoding='utf-8') as file:
        # 如果数据是列表或类似结构，将其转换为字符串
        if isinstance(data, (list, dict)):
            # 适用于列表或字典的简单文本表示
            for item in data:
                file.write(str(item) + '\n')
        else:
            # 如果是单一数据结构，直接转换
            file.write(str(data))

    with open(os.path.join(dataset_dir, "ques_list.pkl"), "rb") as file:
        data = pickle.load(file)

    with open('ques_list.txt', 'w',encoding='utf-8') as file:
        # 如果数据是列表或类似结构，将其转换为字符串
        if isinstance(data, (list, dict)):
            # 适用于列表或字典的简单文本表示
            for item in data:
                file.write(str(item) + '\n')
        else:
            # 如果是单一数据结构，直接转换
            file.write(str(data))

    # with open(os.path.join(ckpt_path, "aucs.pkl"), "wb") as f:
    #     pickle.dump(aucs, f)
    # with open(os.path.join(ckpt_path, "loss_means.pkl"), "wb") as f:
    #     pickle.dump(loss_means, f)
def knowledge_process(knowledge_state):
    k_all=[]
    k_low = []
    for row in tqdm(knowledge_state):
        # 将列表转换为以逗号分隔的字符串，并写入文件
        k_all.append(row.tolist())

    for sublist in k_all:
    # 创建一个字典来存储每个子列表中值小于0.5的元素及其索引
        temp_dict = {index: value for index, value in enumerate(sublist) if value < 0.5}
        # 将字典添加到 k_low 列表中
        k_low.append(temp_dict)



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_name",
        type=str,
        default="dkt",
        help="The name of the model to train. \
            The possible models are in [dkt, dkt+, dkvmn, sakt, gkt]. \
            The default model is dkt."
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="Generation",
        help="The name of the dataset to use in training. \
            The possible datasets are in \
            [ASSIST2009, ASSIST2015, Algebra2005, Statics2011]. \
            The default dataset is ASSIST2009."
    )
    args = parser.parse_args()

    main(args.model_name, args.dataset_name)
