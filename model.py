import torch.nn as nn

class CNN(nn.Module):
    def __init__(self,input_dim=3,hidden1_dim=32,hidden2_dim=64,hidden3_dim=128,kernel_size=3,padding=1,batch_norm=False,dropout=0):
        super().__init__()
        self.net=nn.Sequential(
            nn.Conv2d(input_dim,hidden1_dim,kernel_size,padding=padding), 
            nn.BatchNorm2d(hidden1_dim) if batch_norm else nn.Identity(), #32*32
            nn.ReLU(),
            nn.MaxPool2d(2),  #16*16
            nn.Conv2d(hidden1_dim,hidden2_dim,kernel_size,padding=padding),  #16*16
            nn.BatchNorm2d(hidden2_dim) if batch_norm else nn.Identity(),
            nn.ReLU(),
            nn.MaxPool2d(2),  #8*8
            nn.Conv2d(hidden2_dim,hidden3_dim,kernel_size,padding=padding), #8*8
            nn.BatchNorm2d(hidden3_dim) if batch_norm else nn.Identity(),
            nn.ReLU(),
            nn.MaxPool2d(2),  #4*4
            nn.Flatten(),  #128*4*4
            nn.Dropout(dropout),
            nn.Linear(hidden3_dim*4*4,10)
        )

    def forward(self,x):
        return self.net(x)