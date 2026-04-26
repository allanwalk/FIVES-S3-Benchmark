import argparse
from glob import glob 
from bunch import Bunch
from loguru import logger
from ruamel.yaml import safe_load
import torch
from torch.utils.data import DataLoader

import networks as models
from datasets.fives import FIVES
from datasets.chase import CHASEDBDataset
from datasets.drive import DRIVEDataset
from datasets.utils import fives_loader
from trainer import Trainer
from utils import losses
from utils.helpers import get_instance, seed_torch


def main(CFG):
    seed_torch()
    logger.info(f'RUNNING with the following configurations!!! \n \n {CFG} \n\n')


    if CFG['dataset']['type'] == 'FIVES':
        img_dir = CFG['dataset']['path'] + "/Original"
        gt_dir  = CFG['dataset']['path'] + "/Ground truth"
        split_dir = CFG['dataset']['split_dir']

        # Load train/val split from txt files (aligned with S3 experiment)
        labeled_txt = CFG['dataset'].get('labeled_txt', 'labeled.txt')
        with open(f"{split_dir}/{labeled_txt}") as f:
            train_files = [l.strip() for l in f.readlines() if l.strip()]
        with open(f"{split_dir}/val.txt") as f:
            val_files = [l.strip() for l in f.readlines() if l.strip()]

        train_images = [f"{img_dir}/{fn}" for fn in train_files]
        train_masks  = [f"{gt_dir}/{fn}" for fn in train_files]
        val_images   = [f"{img_dir}/{fn}" for fn in val_files]
        val_masks    = [f"{gt_dir}/{fn}" for fn in val_files]

        logger.info(f"FIVES split: train={len(train_files)}, val={len(val_files)}")

        train_dataset = FIVES(CFG=CFG, images_path=train_images, mask_paths=train_masks, mode='train')
        val_dataset   = FIVES(CFG=CFG, images_path=val_images, mask_paths=val_masks, mode='val')

        train_loader = DataLoader(train_dataset, batch_size=CFG.batch_size,
                                  shuffle=True, drop_last=True,
                                  pin_memory=True, num_workers=CFG.num_workers)
        val_loader   = DataLoader(val_dataset, batch_size=CFG.batch_size,
                                  drop_last=True,
                                  pin_memory=True, num_workers=CFG.num_workers)
        
    elif CFG['dataset']['type'] == 'CHASEDB':

        train_dataset = CHASEDBDataset(CFG['dataset']['train_path'] + "/image/*", CFG['dataset']['train_path'] + "/label/*" )
        val_dataset = CHASEDBDataset(CFG['dataset']['valid_path'] + "/images/*", CFG['dataset']['valid_path']  + "/labels/*")

        ## Loader
        train_loader = DataLoader(train_dataset, batch_size=CFG.batch_size, pin_memory=True, drop_last=True, num_workers=CFG.num_workers)
        val_loader  = DataLoader(val_dataset, batch_size=CFG.batch_size, pin_memory=True, drop_last=True, num_workers=CFG.num_workers)

    elif CFG['dataset']['type'] == 'DRIVE':

        train_path = '/mnt/qb/berens/users/jfadugba97/RetinaSegmentation/datasets/data_aug/Aug_data/DRIVE/train/'
        valid_path = '/mnt/qb/berens/users/jfadugba97/RetinaSegmentation/datasets/data_aug/Aug_data/DRIVE/validate/'

        train_dataset = DRIVEDataset(train_path)
        val_dataset = DRIVEDataset(valid_path)

        # Loader
        train_loader = DataLoader(train_dataset, batch_size=CFG.batch_size,
                                pin_memory=False, drop_last=True, num_workers=CFG.num_workers)
        val_loader = DataLoader(val_dataset, batch_size=CFG.batch_size,
                                pin_memory=False, drop_last=True, num_workers=CFG.num_workers)
        
    else:
        raise NotImplementedError("Dataset type should be either DRIVE | FIVES | CHASEDB ")
        
            

    model = get_instance(models, 'model', CFG)
    loss = get_instance(losses, 'loss', CFG)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    trainer = Trainer(
        model=model,
        loss=loss,
        CFG=CFG,
        train_loader=train_loader,
        val_loader=val_loader,
        device = device
    )

    trainer.train()
    


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument("-cf", "--config", help="Configuration file to load", )
    args = parser.parse_args()

    with open(args.config, encoding='utf-8') as file:
        CFG = Bunch(safe_load(file))

    main(CFG)

# python -u src/train.py --config configs/manet.yaml 