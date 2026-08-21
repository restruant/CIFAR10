import torch
import os
from evaluate import evaluate_accuracy,evaluate_loss


def train_record(model,train_loader,test_loader,loss_fn,optimizer,scheduler,epochs,save_path="checkpoints/best_model.pth",patience=3 ):
    model.train()
    
    history=[]
    csv_history=[]
    best_loss=float("inf")
    patience_count=0

    device=next(model.parameters()).device
    os.makedirs(os.path.dirname(save_path),exist_ok=True)

    for epoch in range(epochs):
        sum_loss=0
        count=0
        for x,y in train_loader:
            x,y=x.to(device),y.to(device)
            loss=loss_fn(model(x),y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            sum_loss+=loss.item()*len(x)
            count+=len(x)
        train_loss=sum_loss/count
        if scheduler is not None:
            scheduler.step()

        test_loss=evaluate_loss(model,loss_fn,test_loader)
        accuracy=evaluate_accuracy(model,test_loader)
        result={
            "epoch":epoch,
            "train_loss":train_loss,
            "test_loss":test_loss,
            "accuracy":accuracy
        }
        history.append(result)
        csv_result={
            "epoch":epoch,
            "train_loss":f"{train_loss:.4f}",
            "test_loss":f"{test_loss:.4f}",
            "accuracy":f"{accuracy:.4f}"
        }
        csv_history.append(csv_result)

    #Early stop机制+记录test_loss最好模型
        if test_loss<best_loss:
            best_loss=test_loss
            torch.save(
                model.state_dict(),
                save_path
            )
            patience_count=0
        else:
            patience_count+=1

        if patience_count>=patience:
            print(f"Early stopping at epoch {epoch+1}")
            break
            

        if ((epoch+1)%5)==0:
            print(f"Epoch:{epoch+1}/{epochs} | train_loss:{train_loss:.4f} | test_loss:{test_loss:.4f} | accuracy:{accuracy:.4f}")

    return model,history,csv_history




