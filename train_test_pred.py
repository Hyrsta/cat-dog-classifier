import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from dataset_sampling import MyDataset
from CNN_model import Net
from timeit import default_timer as timer
import os

if __name__ == '__main__':

    data_path = r"."
    sample_train = MyDataset(data_path, 0)
    sample_test = MyDataset(data_path, 1)
    net = Net()
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    if not os.path.exists("./params.pth"):
        print("No Params!")

        batch_size = 100
        num_epoches = 10

        train_loader = DataLoader(sample_train, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(sample_test, batch_size=batch_size, shuffle=True)

        net = net.to(device)
        # 定义损失函数和优化器
        loss_fn = nn.CrossEntropyLoss()
        # nn.MSELoss()
        optimizer = optim.Adam(net.parameters(), lr=1e-3)
        best_acc = 0.0
        start_time = timer()
        for epoch in range(num_epoches):
            net.train()                         # Put model in train mode
            train_loss, train_acc = 0, 0        # Setup test loss and test accuracy values
            for X, y, _ in train_loader:           # Loop through test_loader batches
                X, y = X.to(device), y.to(device)   # Send data to target device
                y_pred = net(X)                     # 1. Forward pass
                loss = loss_fn(y_pred, y)           # 2. Calculate and accumulate loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                # 每批次的损失累加
                train_loss += loss.item() * y.size(0)
                # 每批次的精度累加
                y_pred_class = torch.argmax(torch.softmax(y_pred, dim=1), dim=1)
                train_acc += (y_pred_class == y).sum().item()
            net.eval()                      # Put model in eval mode
            test_loss, test_acc = 0, 0      # Setup test loss and test accuracy values
            with torch.inference_mode():    # Send data to target device
                for X, y, _ in test_loader:    # Loop through test_loader batches
                    X, y = X.to(device), y.to(device)       # Send data to target device
                    test_pred = net(X)                      # 1. Forward pass
                    loss = loss_fn(test_pred, y)            # 2. Calculate and accumulate loss
                    # 每批次的损失累加
                    test_loss += loss.item() * y.size(0)
                    # 每批次的精度累加
                    test_pred_labels = torch.argmax(torch.softmax(test_pred, dim=1), dim=1)
                    test_acc += (test_pred_labels == y).sum().item()
            print('epoch: {}, Train Loss: {:.3f}, Train Acc: {:.3f}, '
                  'Test Loss: {:.3f}, Test Acc: {:.3f}'.format(epoch,
                                                               train_loss / (len(sample_train)),
                                                               train_acc / (len(sample_train)),
                                                               test_loss / (len(sample_test)),
                                                               test_acc / (len(sample_test))))
            if test_acc > best_acc:
                torch.save(net.state_dict(), "./params.pth")
        end_time = timer()
        print(f"Total training time: {end_time - start_time:.3f} seconds")

    net.load_state_dict(torch.load("./params.pth"))
    print("best train accuracy model Loaded Successfully!")
    net = net.to(device)
    classes = ['cat', 'dog']
    sample_pred = MyDataset(data_path, 2)
    pred_loader = DataLoader(sample_pred, shuffle=True)
    net.eval()
    pred_dict = {}
    pred_acc = 0.0
    for X, y, img_name in pred_loader:
        X, y = X.to(device), y.to(device)
        output = net(X)
        index = torch.argmax(output, dim=1)
        pred_acc += (index == y).sum().item()
        pred = classes[index]
        pred_dict[img_name[0][img_name[0].rfind('/')+1:]] = pred
    print(pred_dict)
    print('Prediction Acc: {:.3f}'.format(pred_acc/(len(sample_pred))))
