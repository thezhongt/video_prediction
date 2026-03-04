
#based on code from https://github.com/YuxinZhaozyx/pytorch-VideoDataset

import os
import torch
from torch.utils.data import Dataset
from random import sample

OFFSET = 30

def collate_fn(batch): #combining different videos into one output batch
    X = torch.stack([tup[0] for tup in batch])
    pos_idxs = []
    vid_idxs = []

    for i in range(0, len(batch)):
        vid_idxs += batch[i][1].tolist()
        pos_idxs += [i]*len(batch[i][1])

    idxs = torch.LongTensor([pos_idxs,vid_idxs])
    return X, idxs


class VideoDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.transform = transform
        self.data_dir = data_dir
        #get list of file paths from data directory
        self.file_paths = sorted(os.listdir(data_dir))


    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, index):
        video = os.path.join(self.data_dir,self.file_paths[index])

        if self.transform:
            video = self.transform(video)
        X = torch.Tensor(video)
        L = X.shape[1]
        idxs = torch.LongTensor(sample(range(OFFSET,L-OFFSET), 5)) #TODO: gets a random index between 1 and L, never the first frame
        return X, idxs
