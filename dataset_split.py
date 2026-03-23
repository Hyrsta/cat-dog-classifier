import os
import random
import shutil


def classify(path1, path2, path3):
    test_rate = 0.2
    pred_rate = 0.1
    test_num = int(len(os.listdir(path1)) * test_rate)
    pred_num = int(len(os.listdir(path1)) * pred_rate)

    test_sample = random.sample(os.listdir(path1), test_num)
    print(len(test_sample))
    for name in test_sample:
        shutil.move(os.path.join(path1, name), os.path.join(path2, name))

    pred_sample = random.sample(os.listdir(path1), pred_num)
    print(len(pred_sample))
    for name in pred_sample:
        shutil.move(os.path.join(path1, name), os.path.join(path3, name))

    print("operate success!")


if __name__ == '__main__':
    path_1 = r"./cat_dog"
    path_2 = r"./cat_dog1"
    path_3 = r"./cat_dog2"
    classify(path_1, path_2, path_3)
