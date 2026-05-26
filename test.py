import torch
import time
from model.net import Net
from torch.utils.data import DataLoader
from dataset.datasets import WDCMDataset,PaviaDataset,ChikuseiDataset,GFDataset
import shutil
from utils import Logger
import argparse
import scipy.io as scio
from tqdm import tqdm
import numpy as np
import os
from metrics import calc_psnr, calc_ssim, calc_sam, calc_rmse, calc_ergas

def str2bool(v):
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    if v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    raise argparse.ArgumentTypeError('Boolean value expected.')

def prepare(sample_batched, device):
    for key in sample_batched.keys():
        sample_batched[key] = sample_batched[key].to(device)
    return sample_batched

def main():
    parser = argparse.ArgumentParser()

    ### log setting

    parser.add_argument('--save_dir', type=str, default='./runs/test/WDCM_noTS',
                        help='Directory to save log, arguments, models and images')
    parser.add_argument('--reset', type=str2bool, default=True,
                        help='Delete save_dir to create a new one')
    parser.add_argument('--log_file_name', type=str, default='test.log',
                        help='Log file name')
    parser.add_argument('--logger_name', type=str, default='test',
                        help='Logger name')
    parser.add_argument('--cpu', type=str2bool, default=False,
                        help='Use CPU to run code')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--dataset', type=str, default='WDCM', choices=['WDCM','Pavia','Chikusei','GF'],
                        help='Which dataset to train and test')
    parser.add_argument('--dataset_dir', type=str, default='',
                        help='Directory of dataset')
    parser.add_argument('--ratio', type=int, default=8)
    ### model setting
    parser.add_argument('--hsi_channel', type=int, default=191)
    parser.add_argument('--msi_channel', type=int, default=10)
    parser.add_argument('--msi_embed_dim', type=int, default=256)
    parser.add_argument('--hsi_embed_dim', type=int, default=32)
    parser.add_argument('--hsi_heads', type=int, default=4)
    parser.add_argument('--msi_heads', type=int, default=4)
    parser.add_argument('--patch_size', type=int, default=16)
    parser.add_argument('--n_feats', type=int, default=64)
    parser.add_argument('--hsi_num_layers', type=int, default=4)
    parser.add_argument('--msi_num_layers', type=int, default=4)
    parser.add_argument('--hsi_res_blocks', type=int, default=4)
    parser.add_argument('--msi_res_blocks', type=int, default=4)
    parser.add_argument('--model_path', type=str, default='./runs/train/WDCM_noTS/model/model_04000.pt',
                        help='The path of model to evaluation')
    parser.add_argument('--depth', type=tuple, default=(4,))
    parser.add_argument('--img_H', type=int, default=128)
    parser.add_argument('--img_W', type=int, default=128)


    args = parser.parse_args()


    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    ## make save_dir
    if (os.path.exists(args.save_dir)):
        if (not args.reset):
            raise SystemExit(
                'Error: save_dir "' + args.save_dir + '" already exists! Please set --reset True to delete the folder.')
        else:
            shutil.rmtree(args.save_dir)

    os.makedirs(args.save_dir)

    #os.makedirs(os.path.join(args.save_dir, 'save_results'))

    args_file = open(os.path.join(args.save_dir, 'args.txt'), 'w')
    for k, v in vars(args).items():
        args_file.write(k.rjust(30, ' ') + '\t' + str(v) + '\n')

    logger = Logger(log_file_name=os.path.join(args.save_dir, args.log_file_name),
                     logger_name=args.logger_name).get_log()



    if (args.dataset == 'WDCM'):
        data_test = WDCMDataset(args.dataset_dir, ratio=args.ratio, type='test')
        testLoader = DataLoader(data_test, batch_size=1)
    elif (args.dataset=='Pavia'):
        data_test=PaviaDataset(args.dataset_dir, ratio=args.ratio, type='test')
        testLoader = DataLoader(data_test,batch_size=1)
    elif (args.dataset == 'Chikusei'):
        data_test = ChikuseiDataset(args.dataset_dir, ratio=args.ratio, type='test')
        testLoader = DataLoader(data_test, batch_size=1)
    elif (args.dataset == 'GF'):
        data_test = GFDataset(args.dataset_dir, ratio=args.ratio, type='test')
        testLoader = DataLoader(data_test, batch_size=1)



    _model = Net(args).to(device)

    logger.info('load_model_path: ' + args.model_path)
    saved_state_dict = torch.load(args.model_path, map_location=device)
    model_state_dict = _model.state_dict()
    matched_state_dict = {
        k: v for k, v in saved_state_dict.items()
        if k in model_state_dict and model_state_dict[k].shape == v.shape
    }
    logger.info('loaded matched parameters: %d / %d' % (len(matched_state_dict), len(model_state_dict)))
    model_state_dict.update(matched_state_dict)

    _model.load_state_dict(model_state_dict)

    times = []
    toc = time.time()
    ### test
    logger.info('Test process...')
    psnr = []
    ssim = []
    sam = []
    ergas = []
    rmse = []
    _model.eval()
    with torch.no_grad():
        for i_batch, sample_batched in enumerate(tqdm(testLoader)):
            sample_batched = prepare(sample_batched, device)
            hrhsi = sample_batched['hrhsi']
            hrmsi = sample_batched['hrmsi']
            lrhsi = sample_batched['lrhsi']

            with torch.no_grad():
                sr = _model(lrhsi, hrmsi)

            sr = torch.clamp(sr, 0.0, 1.0)
            psnr.append(calc_psnr(hrhsi.detach(), sr.detach()))
            ssim.append(calc_ssim(hrhsi.detach(), sr.detach()))
            sam.append(calc_sam(hrhsi.detach(), sr.detach()))
            ergas.append(calc_ergas(hrhsi.detach(), sr.detach()))
            rmse.append(calc_rmse(hrhsi.detach(), sr.detach()))


            sr = (np.transpose(sr.cpu().numpy(), (0, 2, 3, 1)))

            # hrhsi = (np.transpose(hrhsi.cpu().numpy(), (0, 2, 3, 1)))
            # hrmsi = (np.transpose(hrmsi.cpu().numpy(), (0, 2, 3, 1)))
            # lrhsi = (np.transpose(lrhsi.cpu().numpy(), (0, 2, 3, 1)))

            save_path = os.path.join(args.save_dir, 'img{}.mat'.format(i_batch))
            scio.savemat(save_path, {'fus': sr[0]})
            #scio.savemat(save_path, {'hsi': lrhsi[0], 'msi': hrmsi[0], 'label': hrhsi[0], 'fus': sr[0]})

        psnr_ave = np.mean(psnr)
        ssim_ave = np.mean(ssim)
        sam_ave = np.mean(sam)
        ergas_ave = np.mean(ergas)
        rmse_ave = np.mean(rmse)

        logger.info(
            'Test PSNR (now): %.6f \t SSIM (now): %.6f \t SAM (now): %.6f \t ERGAS (now): %.6f \t RMSE (now): %.6f' % (
            psnr_ave, ssim_ave, sam_ave, ergas_ave, rmse_ave))
        logger.info('Test over.')

    tic = time.time()
    times.append(tic - toc)
    print("Running Time: {:.6f}".format(np.mean(times)))


if __name__ == '__main__':
    main()
