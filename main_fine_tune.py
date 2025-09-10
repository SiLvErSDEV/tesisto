from src.utils import *
from src.train import training
from src.model import PBT
import numpy as np
import random
import torch
import pandas as pd

def fine_tune(config):
    if config["load"]:
        checkpoint = torch.load(config["load"])
        dict_channels = checkpoint["dict_channels"]

    train_data_set = SeqDataset(
        dim_token=config["d_input"],
        num_tokens_per_channel=config["num_tokens_per_channel"],
        reduce_num_chs_to=False,
        augmentation=config["augmentation"],
    )
    test_data_set = SeqDataset(
        dim_token=config["d_input"],
        num_tokens_per_channel=config["num_tokens_per_channel"],
        reduce_num_chs_to=False,
    )

    if config["data_set"] == "BNCI2014001":
        data, labels, meta, channels = get_BNCI2014001(
            subject=list(range(1, 10)),
            freq_min=config["freq"][0],
            freq_max=config["freq"][1],
        )
        train_data = data[np.where(meta["session"] == "session_T")]
        train_labels = labels[np.where(meta["session"] == "session_T")]
        train_meta = meta.iloc[np.where(meta["session"] == "session_T")]
        test_data = data[np.where(meta["session"] == "session_E")]
        test_labels = labels[np.where(meta["session"] == "session_E")]
        test_meta = meta.iloc[np.where(meta["session"] == "session_E")]
        train_data = zero_mean_unit_var(mne_epochs=train_data, meta_data=train_meta)
        test_data = zero_mean_unit_var(mne_epochs=test_data, meta_data=test_meta)

    elif config["data_set"] == "BNCI2014004":
        data, labels, meta, channels = get_BNCI2014004(
            subject=list(range(1, 10)),
            freq_min=config["freq"][0],
            freq_max=config["freq"][1],
        )
        train_data = data[
            np.where(
                (meta["session"] == "session_0")
                | (meta["session"] == "session_1")
                | (meta["session"] == "session_2")
            )
        ]
        train_labels = labels[
            np.where(
                (meta["session"] == "session_0")
                | (meta["session"] == "session_1")
                | (meta["session"] == "session_2")
            )
        ]
        train_meta = meta.iloc[
            np.where(
                (meta["session"] == "session_0")
                | (meta["session"] == "session_1")
                | (meta["session"] == "session_2")
            )
        ]
        test_data = data[
            np.where(
                (meta["session"] == "session_3") | (meta["session"] == "session_4")
            )
        ]
        test_labels = labels[
            np.where(
                (meta["session"] == "session_3") | (meta["session"] == "session_4")
            )
        ]
        test_meta = meta.iloc[
            np.where(
                (meta["session"] == "session_3") | (meta["session"] == "session_4")
            )
        ]
        train_data = zero_mean_unit_var(mne_epochs=train_data, meta_data=train_meta)
        test_data = zero_mean_unit_var(mne_epochs=test_data, meta_data=test_meta)

    elif config["data_set"] == "custom":
        train_data = np.load("train_data.npy")
        train_labels = np.load("train_labels.npy")
        train_meta = pd.read_csv("train_metadata.csv")
        test_data = np.load("test_data.npy")
        test_labels = np.load("test_labels.npy")
        test_meta = pd.read_csv("test_metadata.csv")
        channels = [
            'EEGFp1CPz', 'EEGFpzCPz', 'EEGFp2CPz', 'EEGF7CPz', 'EEGF3CPz', 'EEGFzCPz', 'EEGF4CPz',
            'EEGFC5CPz', 'EEGFC1CPz', 'EEGFC2CPz', 'EEGFC6CPz', 'EEGT7CPz', 'EEGC3CPz', 'EEGCzCPz',
            'EEGC4CPz', 'EEGT8CPz', 'EEGCP5CPz', 'EEGCP1CPz', 'EEGCP2CPz', 'EEGCP6CPz', 'EEGP7CPz',
            'EEGP3CPz', 'EEGPzCPz', 'EEGP4CPz', 'EEGP8CPz', 'EEGO1CPz', 'EEGO2CPz', 'EEGAF7CPz',
            'EEGAF3CPz', 'EEGF5CPz', 'EEGF1CPz', 'EEGF2CPz', 'EEGFCzCPz', 'EEGFC4CPz', 'EEGC5CPz',
            'EEGC1CPz', 'EEGC2CPz', 'EEGC6CPz', 'EEGCP3CPz', 'EEGCP4CPz', 'EEGP5CPz', 'EEGP1CPz',
            'EEGP2CPz', 'EEGP6CPz', 'EEGPO3CPz', 'EEGPO4CPz', 'EEGFT7CPz', 'EEGFT8CPz', 'EEGTP7CPz',
            'EEGTP8CPz', 'EEGPO7CPz', 'EEGPO8CPz', 'EEGFT9CPz', 'EEGFT10CPz', 'EEGP9CPz', 'EEGP10CPz',
            'EEGAFF1CPz', 'EEGAFzCPz', 'EEGAFF2CPz', 'EEGFFC5hCPz', 'EEGFFC3hCPz', 'EEGFFC4hCPz',
            'EEGFCC5hCPz', 'EEGFCC3hCPz'
        ]
        # Datos ya normalizados, omitir zero_mean_unit_var
        # train_data = zero_mean_unit_var(mne_epochs=train_data, meta_data=train_meta)
        # test_data = zero_mean_unit_var(mne_epochs=test_data, meta_data=test_meta)

    else:
        raise ValueError("Please choose data_set in {BNCI2014001, BNCI2014004, custom}")

    train_data_set.append_data_set(
        data_set=train_data, channel_names=channels, label=train_labels
    )
    test_data_set.append_data_set(
        data_set=test_data, channel_names=channels, label=test_labels
    )

    if config["load"]:
        train_data_set.prepare_data_set(dict_channels)
        test_data_set.prepare_data_set(dict_channels)
    else:
        train_data_set.prepare_data_set()
        test_data_set.prepare_data_set(train_data_set.dict_channels)

    model = PBT(
        d_input=config["d_input"],
        n_classes=len(set(test_labels)),
        num_embeddings=torch.max(
            torch.cat(list(train_data_set.dict_channels.values()))
        ).item() + 1,
        num_tokens_per_channel=config["num_tokens_per_channel"],
        d_model=config["d_model"],
        n_blocks=config["num_transformer_blocks"],
        num_heads=config["num_heads"],
        dropout=config["dropout"],
        device=device,
        learnable_cls=config["learnable_cls"],
        bias_transformer=config["bias_transformer"],
        bert=True if config["bert_supervised"] or config["pre_train_bert"] else False,
    )

    if config["load"]:
        checkpoint["model_state_dict"].pop("cls_head.weight")
        checkpoint["model_state_dict"].pop("cls_head.bias")
        checkpoint["model_state_dict"].pop("linear_projection_out.weight")
        model.load_state_dict(checkpoint["model_state_dict"], strict=False)

    training(
        parameter=config,
        model=model,
        train_data_set=train_data_set,
        test_data_set=test_data_set,
        n_classes=len(set(test_labels)),
    )


if __name__ == "__main__":
    config = {
        "pre_train_bert": False,
        "freq": [8, 45],
        "normalization": "zscore",
        "d_input": 64,
        "d_model": 128,
        "dim_feedforward": 128 * 4,
        "num_tokens_per_channel": 8,
        "num_transformer_blocks": 4,
        "num_heads": 4,
        "bert_supervised": False,
        "learnable_cls": False,
        "bias_transformer": True,
        "lr": 3e-4,
        "lr_warm_up_iters": 50,
        "batch_size": 64,
        "num_epochs": 40,
        "betas": (0.9, 0.95),
        "clip_gradient": 1.0,
        "weight_decay": 0.01,
        "weight_decay_pos_embedding": 0.0,
        "weight_decay_cls_head": 0.0,
        "dropout": 0.1,
        "label_smoothing": 0,
        "augmentation": [],  # Desactivar time_shifts
        "wandb_log": False,  # Desactivar wandb
        "wandb_name": False,
        "wandb_proj": "Patched Brain Transformer",
        "wandb_watch": False,
        "save": False,
        "checkpoints": False,
        "load": False,
        "seed": 42,
        "compile_model": False,
        "data_set": "custom",
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for i in range(1, 4):
        config["seed"] = i
        torch.manual_seed(config["seed"])
        torch.cuda.manual_seed(config["seed"])
        np.random.seed(config["seed"])
        random.seed(config["seed"])
        torch.backends.cudnn.deterministic = True
        fine_tune(config)