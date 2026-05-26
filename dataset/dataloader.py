from torch.utils.data import DataLoader
from dataset.datasets import WDCMDataset,PaviaDataset,ChikuseiDataset,GFDataset


def get_dataloader(args):

    if (args.dataset == 'WDCM'):
        data_train = WDCMDataset(args.dataset_dir, ratio=args.ratio, type='train')
        trainLoader = DataLoader(data_train, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=True)
        data_eval = WDCMDataset(args.dataset_dir, ratio=args.ratio, type='eval')
        evalLoader = DataLoader(data_eval, batch_size=1, num_workers=args.num_workers)
        dataloader = {'train': trainLoader, 'eval': evalLoader}
    elif(args.dataset=='Pavia'):
        data_train=PaviaDataset(args.dataset_dir, ratio=args.ratio, type='train')
        trainLoader=DataLoader(data_train, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=True)
        data_eval=PaviaDataset(args.dataset_dir, ratio=args.ratio, type='eval')
        evalLoader = DataLoader(data_eval, batch_size=1, num_workers=args.num_workers)
        dataloader = {'train': trainLoader, 'eval': evalLoader}
    elif(args.dataset=='Chikusei'):
        data_train=ChikuseiDataset(args.dataset_dir, ratio=args.ratio, type='train')
        trainLoader=DataLoader(data_train, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=True)
        data_eval=ChikuseiDataset(args.dataset_dir, ratio=args.ratio, type='eval')
        evalLoader = DataLoader(data_eval, batch_size=1, num_workers=args.num_workers)
        dataloader = {'train': trainLoader, 'eval': evalLoader}
    elif (args.dataset == 'GF'):
        data_train = GFDataset(args.dataset_dir, ratio=args.ratio, type='train')
        trainLoader = DataLoader(data_train, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=True)
        data_eval = GFDataset(args.dataset_dir, ratio=args.ratio, type='eval')
        evalLoader = DataLoader(data_eval, batch_size=1, num_workers=args.num_workers)
        dataloader = {'train': trainLoader, 'eval': evalLoader}

    else:
        raise SystemExit('Error: no such type of dataset!')

    return dataloader
