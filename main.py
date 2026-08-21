import torch
from dataset import get_loader
from model import CNN
from evaluate import evaluate_loss,evaluate_accuracy
from train import train_record
from config import CONFIG
from config import EXPERIMENT_CONFIG
import os
import csv
import matplotlib.pyplot as plt
import pandas as pd


def get_best_result(history):
    result=min(history,key=lambda i:i["test_loss"])
    return result

def get_optimizer(model,experiment_config):
    if experiment_config["optimizer"]=="SGD":
        optimizer=torch.optim.SGD(model.parameters(),lr=experiment_config["lr"],weight_decay=experiment_config["weight_decay"])
    elif experiment_config["optimizer"]=="Adam":
        optimizer=torch.optim.Adam(model.parameters(),lr=experiment_config["lr"],weight_decay=experiment_config["weight_decay"])
    return optimizer

def get_scheduler(optimizer,experiment_config):
    if experiment_config["scheduler"]=="none":
        return None
    
    if experiment_config["scheduler"]=="StepLR":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=5,
            gamma=experiment_config["gamma"]
        )

def run_experiment(seed,epochs,experiment_name,experiment_config,device,summarize_history):

    save_path=f"checkpoints/{experiment_name}/best_model.pth"
    os.makedirs(os.path.dirname(save_path),exist_ok=True)

    train_loader,test_loader=get_loader(experiment_config)
    torch.manual_seed(seed)
    model=CNN(batch_norm=experiment_config["batch_norm"],dropout=experiment_config["dropout"])
    model.to(device)
    loss_fn=torch.nn.CrossEntropyLoss()
    optimizer=get_optimizer(model,experiment_config)
    scheduler=get_scheduler(optimizer,experiment_config)
    model,history,csv_history=train_record(model,train_loader,test_loader,loss_fn,optimizer,scheduler,epochs,save_path)

    final_loss=evaluate_loss(model,loss_fn,test_loader)
    final_accuracy=evaluate_accuracy(model,test_loader)
    print(f"{experiment_name}:最终模型的loss={final_loss:.4f},accuracy={final_accuracy:.4f}")
    model.load_state_dict(torch.load(save_path,weights_only=True))
    best_loss=evaluate_loss(model,loss_fn,test_loader)
    best_accuracy=evaluate_accuracy(model,test_loader)
    print(f"{experiment_name}:表现最好的模型的loss={best_loss:.4f},accuracy={best_accuracy:.4f}")

    #结果记录
    os.makedirs(f"results/{experiment_name}",exist_ok=True)
    with open(f"results/{experiment_name}_training_history.csv","w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=["epoch","train_loss","test_loss","accuracy"])
        writer.writeheader()
        writer.writerows(csv_history)

    result=get_best_result(history)
    final_result={
        "experiment":experiment_name,
        "optimizer":experiment_config["optimizer"],
        "lr":experiment_config["lr"],
        "weight_decay":experiment_config["weight_decay"],
        "data_augmentation":experiment_config["augmentation"],
        "dropout":experiment_config["dropout"],
        "batch_norm":experiment_config["batch_norm"],
        "scheduler":experiment_config["scheduler"],
        "gamma":experiment_config["gamma"],
        "epoch":result["epoch"],
        "train_loss":result["train_loss"],
        "best_test_loss":result["test_loss"],
        "accuracy":result["accuracy"]
    }
    summarize_history.append(final_result)

    #画图
    epoch_list=[item["epoch"] for item in history]
    train_loss_list=[item["train_loss"] for item in history]
    test_loss_list=[item["test_loss"] for item in history]
    accuracy_list=[item["accuracy"] for item in history]

    plt.figure(figsize=(6,4))
    plt.plot(epoch_list,train_loss_list,label="train_loss")
    plt.plot(epoch_list,test_loss_list,label="test_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Epoch-Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"results/{experiment_name}/loss_baseline.png")
    #plt.show()

    plt.figure(figsize=(6,4))
    plt.plot(epoch_list,accuracy_list,label="accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Epoch-Accuracy")
    plt.ylim(0,1.2)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"results/{experiment_name}/accuracy_baseline.png")
    #plt.show()



#main
seed=CONFIG["seed"]
epochs=CONFIG["epochs"]
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs("results",exist_ok=True)
summarize_history=[]

for experiment_name,experiment_config in EXPERIMENT_CONFIG.items():
    run_experiment(seed,epochs,experiment_name=experiment_name,experiment_config=experiment_config,device=device,summarize_history=summarize_history)

df=pd.DataFrame(summarize_history)

baseline_accuracy=df.loc[df["experiment"]=="baseline","accuracy"].iloc[0]
df["accuracy_improvement"]=df["accuracy"]-baseline_accuracy

sorted_df=df.sort_values(by=["accuracy"],ascending=[False])

df.to_csv(
    "results/experiment_summary.csv",
    index=False
)

print(sorted_df)







