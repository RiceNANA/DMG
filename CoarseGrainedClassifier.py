from library.utils import read_jsonlines
from library.args import *
from library.path import *
from manager.dataManager import GetSubFunctionData
import torch
import torch.optim as optim
import torch.nn as nn
from model_editor.model import CoarseGrainClassifier
from library.indicator import Indicator

def main():
    train_data = read_jsonlines(sub_contract_train_NoDistinguish_functionlevel)
    train_data = GetSubFunctionData(train_data)
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=BATCH_SIZE, collate_fn=train_data.collate_fn)
    model = CoarseGrainClassifier(function_vocab_size, function_emb_size, function_hidden_size, function_heads, function_layers).to(device)
    optimizer = optim.Adam(model.parameters(), lr=function_LR)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(EPOCHS):
        epoch_loss = 0
        for step, data in enumerate(train_loader):
            batch_name, batch_label, batch_function = data
            print(batch_label)
            predict = model(batch_function.to(device))
            loss = criterion(predict, batch_label.to(device))
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()  # 清空梯度
            epoch_loss += loss.item()  # 累加损失
        avg_epoch_loss = epoch_loss / len(train_loader)  # 计算平均损失
        print(f'Epoch: {epoch}, Average Loss: {avg_epoch_loss}')
        torch.cuda.empty_cache()

    # 保存模型
    torch.save(model.state_dict(), function_model)

    # 在测试集合上使用模型进行预测和评估
    test_data = read_jsonlines(sub_contract_test_NoDistinguish_functionlevel)
    test_data = GetSubFunctionData(test_data)
    test_loader = torch.utils.data.DataLoader(test_data, batch_size=BATCH_SIZE, collate_fn=test_data.collate_fn)
    model.eval()
    with torch.no_grad():
        predicts = []
        targets = []
        for step, data in enumerate(test_loader):
            batch_name, batch_label, batch_function = data
            predict = model(batch_function.to(device))
            predict = predict.argmax(dim=1)
            predicts.extend(predict.detach().cpu().numpy())
            targets.extend(batch_label.detach().cpu().numpy())
    print("predicts:", predicts, "\n targets:", targets)
    score = Indicator(predicts, targets)

    Accuracy, Precision, Recall, F_meature = score.getMetrics()
    Specific = score.getSpecific()
    TPR, FPR = score.getfprtpr()
    MCC = score.getMCC()
    Gmean = score.getGMean()
    print("Accuracy:", Accuracy)
    print("Precision:", Precision)
    print("Recall:", Recall)
    print("F-meature:", F_meature)
    print("Specific:", Specific)
    print("MCC:", MCC)
    print("Gmean:", Gmean)
    print("TPR:", TPR)
    print("FPR:", FPR)

if __name__ == '__main__':
    main()