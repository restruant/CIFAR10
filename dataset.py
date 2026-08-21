import torch
import torchvision
import torchvision.transforms as transforms
from config import CONFIG
from torch.utils.data import DataLoader

def get_loader(config):
    batch_size=CONFIG["batch_size"]
    seed=CONFIG["seed"]
    torch.manual_seed(seed)

    #定义transform和数据集
    transform=transforms.Compose([
        transforms.ToTensor(),
    ])
    train_dataset=torchvision.datasets.CIFAR10(
        root="./dataset",
        train=True,
        download=True,
        transform=transform
    )

    test_dataset=torchvision.datasets.CIFAR10(
        root="./dataset",
        train=False,
        download=True,
        transform=transform
    )

    #计算mean和std
    train_loader=DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    #batch welfore求得mean和std
    mean=torch.zeros(3)
    M=torch.zeros(3)
    count=0
    for x,y in train_loader:
        pixels=x.reshape(len(x),3,-1)
        add_number=pixels.size(0)*pixels.size(2)
        mean_batch=(pixels.sum(dim=(0,2)))/add_number
        M_batch=((pixels-mean_batch[None,:,None])**2).sum(dim=(0,2))
        mean_old=mean.clone() #强调保存更新前的mean
        mean+=add_number*(mean_batch-mean)/(count+add_number)
        M+=M_batch+count*add_number*((mean_old-mean_batch)**2)/(count+add_number)
        count+=add_number
    std=torch.sqrt(M/count)

    #更改transform重建训练集和测试集
    test_transform=transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean,std)
        ])
    test_dataset.transform=test_transform

    if config["augmentation"]:
        train_transform=transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomCrop(size=32,padding=4),
                transforms.ToTensor(),
                transforms.Normalize(mean,std)
            ])
    else:
        train_transform=test_transform

    train_dataset.transform=train_transform

    #确定train_loader和test_loader
    train_loader=DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True
    )
    test_loader=DataLoader(
        dataset=test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader,test_loader

