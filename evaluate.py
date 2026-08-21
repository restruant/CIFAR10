import torch

def evaluate_loss(model,loss_fn,test_loader):
    sum_loss=0
    count=0
    device=next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        for x,y in test_loader:
            x,y=x.to(device),y.to(device)
            loss=loss_fn(model(x),y)
            sum_loss+=loss.item()*len(x)
            count+=len(x)
        final_loss=sum_loss/count
    return final_loss

def evaluate_accuracy(model,test_loader):
    correct=0
    count=0
    device=next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        for x,y in test_loader:
            x,y=x.to(device),y.to(device)
            output=model(x)
            _,pred=torch.max(output,1)
            correct+=(y==pred).sum().item()
            count+=len(x)
        accuracy=correct/count
    return accuracy