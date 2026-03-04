import os
import sys
import torch
import torchvision
import PIL
import transforms
import argparse
import random
import numpy as np
import matplotlib.pyplot as plt
from datasets import VideoDataset, collate_fn, OFFSET
from video_model import VideoModel
from torch import nn

device = "cuda:1"


def train_model(model,optimizer,train_loader,num_epochs):
    loss_func = nn.MSELoss()

    # Training loop
    for epoch in range(num_epochs):
        print_loss = 0.0

        num_batches = 0
        for X, idxs in train_loader:
            B = X.shape[0]
            L = X.shape[2]
            #X = X.to(device)
            idxs_prev = torch.clone(idxs)
            idxs_next = torch.clone(idxs)
            idxs_prev[1,:] = idxs_prev[1,:]-OFFSET
            idxs_next[1,:] = idxs_next[1,:]+OFFSET
            #print(idxs.shape)
            #print(idxs_prev.shape)
            # Trying this
            with torch.no_grad():
                X_prev = X[idxs_prev[0,:], :, idxs_prev[1,:], :, :]
                X_next = X[idxs_next[0,:], :, idxs_next[1,:], :, :]
                y = X[idxs[0,:], :, idxs[1,:], :, :] #(?, 3, 360, 640)
                print("y shape", y.shape)
                print("x_prev shape", X_prev.shape)
                """
                X_rj = X[0,:,0,:,:].permute(1,2,0).cpu().numpy()
                y_rj = y[0].permute(1,2,0).cpu().numpy()
                X_rj = (X_rj * 255).astype(np.uint8)
                y_rj = (y_rj * 255).astype(np.uint8)
                #print(X_rj.shape, y_rj.shape, np.sum(X_rj), np.sum(y_rj))
                plt.imsave("X_rj.png",X_rj)
                plt.imsave("y_rj.png",y_rj)
                """

            optimizer.zero_grad()
            #output = model(X, idxs)
            y = y.to(device)
            X_prev = X_prev.to(device)
            X_next = X_next.to(device)
            output = model(X_prev, X_next)
            print("output shape:", output.shape)

            """
            # TODO: RJ testing
            with torch.no_grad():
               pred_rj = output[0].permute(1,2,0).cpu().numpy()
               pred_rj = (pred_rj * 255).astype(np.uint8)
               #print(np.min(X_rj), np.max(X_rj), np.min(y_rj), np.max(y_rj), np.min(pred_rj), np.max(pred_rj))
               plt.imsave("pred_rj.png",pred_rj)
            """

            loss = loss_func(output, y)
            loss.backward()
            optimizer.step()
            print_loss+=loss.item()
            num_batches+=1

            # Print statistics every 100 batches
            if num_batches % 10 == 0:
                print("Batches: {} Loss: {}".format(num_batches, print_loss))
                sys.stdout.flush()
                print_loss = 0


        torch.save({"model_state_dict": model.state_dict()}, "savedmodel.pt")
        print("Model saved!")
        # Test model each epoch
        #save_info = torch.load("savedmodel.pt")
        #model.load_state_dict(save_info["model_state_dict"])
        #test_model(model,test_loader)


def test_model(model, test_loader):
    model = model.eval()
    for X, idxs in train_loader:
        """y = X[0] #[L,C,H,W]
        y = y.permute(1,2,3,0) #[L,H,W,C]
        y = y.cpu().numpy()
        for i in range(y.shape[0]):
            image = y[i]
            print(image.shape)
            plt.imsave("temp_{}.png".format(i),image)
        exit(0)
        """

        #X = X.to(device)
        #print(X.shape)
        idxs_prev = torch.clone(idxs)
        idxs_prev[1,:] = idxs_prev[1,:]-OFFSET
        idxs_next = torch.clone(idxs)
        idxs_next[1,:] = idxs_next[1,:]+OFFSET
        #print(idxs[1], idxs_prev[1], idxs_next[1])
        #exit(0)

        with torch.no_grad():
            #output = model(X, idxs)
            X_prev = X[idxs_prev[0,:], :, idxs_prev[1,:], :, :]
            X_next = X[idxs_next[0,:], :, idxs_next[1,:], :, :]
            y = X[idxs[0,:], :, idxs[1,:], :, :]
            #y = y.permute(0,2,3,1)
            X_prev = X_prev.to(device)
            X_next = X_next.to(device)
            output = model(X_prev, X_next)
            output = output.permute(0,2,3,1)
            image = output[0].cpu().numpy()
            print(image.shape)
            image = image * 255
            image = image.astype(np.uint8)
            #counter = 0
            #while os.path.isfile("prediction{}.png".format(counter)):
            #    counter += 1
            #plt.imsave("prediction{}.png".format(counter),image)
            plt.imsave("prediction.png", image)

            #y = X[idxs[0,:], :, idxs[1,:], :, :]
            y = y.permute(0,2,3,1)
            print(y.shape)
            image = y[0].cpu().numpy()
            plt.imsave("actual.png",image)
            X_prev = X_prev.permute(0,2,3,1)
            print(X_prev.shape)
            image = X_prev[0].cpu().numpy()
            plt.imsave("actual_prev.png",image)
            X_next = X_next.permute(0,2,3,1)
            print(X_next.shape)
            image = X_next[0].cpu().numpy()
            plt.imsave("actual_next.png",image)

        return


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="Pass in arguments to train or test")
    parser.add_argument("mode", choices=["train","test"], help="Decide whether to train or test the model")
    args = parser.parse_args()
    L = 300
    D = 1000

    transform=torchvision.transforms.Compose([
        transforms.VideoFilePathToTensor(max_len=L, fps=60, padding_mode='last'),
    ])

    # test for VideoDataset
    dataset = VideoDataset(
        './Inter4K/Inter4K/60fps/nHD/' ,transform=transform
    )

    ids = list(range(len(dataset)))
    random.seed(42)
    random.shuffle(ids)
    num_train = int(len(dataset)*0.9)
    num_test = len(dataset) - num_train
    train_subset = torch.utils.data.Subset(dataset, ids[:num_train])
    test_subset = torch.utils.data.Subset(dataset, ids[num_train:])

    train_loader = torch.utils.data.DataLoader(train_subset, collate_fn = collate_fn, batch_size=4, shuffle=True, num_workers=8)
    test_loader = torch.utils.data.DataLoader(test_subset, collate_fn = collate_fn, batch_size=4, shuffle=True, num_workers=8)

    model = VideoModel(L, D, device)
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001)
    if args.mode == "train":
        train_model(model,optimizer,train_loader,1000)
    else:
        save_info = torch.load("savedmodel.pt")
        model.load_state_dict(save_info["model_state_dict"])
        test_model(model, test_loader)
