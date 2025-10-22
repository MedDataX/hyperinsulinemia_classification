import shap
import numpy as np
import cv2
import pandas as pd
import torch
import os
from tqdm import tqdm 
import glob
from matplotlib import pyplot as plt
from PIL import Image

# from torchvision.models import mobilenet_v3_small, vit_b_16
from torchvision import transforms
from main_train_exec_classify import Net

class Classifer():
    def __init__(self, model_path):
        self.model =  torch.load(model_path, map_location='cuda:0')
        self.input_size = (224,224)
        self.transforms = transforms.Compose((
                                            transforms.ToTensor(),
                                            transforms.ConvertImageDtype(torch.float),
                                            ))

    def preprocess(self, image_path):
        image = cv2.imread(image_path)
        image = self.pad_image(image)
        image = cv2.resize(image, self.input_size)
        image = self.transforms(image)
        return image.unsqueeze(0).cuda()

    def pad_image(self, image):
        # pad image to square
        h, w, c = image.shape
        max_size = max(h, w)
        pad_h = (max_size - h) // 2
        pad_w = (max_size - w) // 2
        image = cv2.copyMakeBorder(image, pad_h, pad_h, pad_w, pad_w, cv2.BORDER_CONSTANT, value=0)
        return image
    
    def predict(self, image_path):
        image = self.preprocess(image_path)
        proba = self.model(image)
        proba = torch.softmax(proba, dim = 1).squeeze().cpu().numpy()
        proba = proba[1]
        return proba

    def shap_predict(self, image): 
        image = image/255.0
        image = torch.Tensor(image)
        image = image.permute(0, 3, 1, 2)
        image = image.cuda()
        
        return self.model(image)
    


def get_images_path(file):
    metatable = pd.read_csv(file)
    metatable = metatable[metatable['dataset'] == 'test']
    files_path = metatable['image_dir'].tolist()
    labels = metatable['label'].tolist()
    img_label_dict = {}
    for i in range(len(files_path)):
        img_label_dict[files_path[i]] = labels[i]
    return img_label_dict
    


if __name__ == '__main__':

    model_state_path  = os.path.join('./trained_param/mobilenetv3_small_diabetes_class_v0_best_ckpt.pt')
    metatable_path = './FattyLiverRadiomics/metatable.csv'
    
    output_dir = './shap_output'
    os.makedirs(output_dir, exist_ok=True)
    # model H 
    classifer = Classifer(model_state_path)

    ### load high possibablity images 
    img_label_dict  = get_images_path(file = metatable_path)
    
    target_files = []
    for img_path, label in tqdm(img_label_dict.items()):
        if label == 1 and classifer.predict(image_path = img_path) >= 0.9:
            target_files.append(img_path)
        if label == 0 and classifer.predict(image_path = img_path) <= 0.05:
            target_files.append(img_path)

    # pass

    # 参数设置
    topk = 4
    batch_size = 50
    n_evals = 10000
    class_names = ['Non-IR', 'IR']
    # 创建masker（指定dtype和模糊核）
    masker = shap.maskers.Image(
        "blur(127,127)", 
        shape=(224,224,3)
    )
    # 创建解释器
    explainer = shap.Explainer(
        classifer.shap_predict, 
        masker,
        output_names=class_names
    )
    # # 计算SHAP值
    for image_path in tqdm(target_files):
        img = Image.open(image_path)  # 形状 (224,224,3)，uint8类型
        img = classifer.pad_image(np.array(img))
        img = cv2.resize(img, (224, 224))
        img = np.expand_dims(img, axis=0)   # 转换为 (1,224,224,3)

        
        shap_values = explainer(
            img,
            max_evals=n_evals,
            batch_size=batch_size,
            outputs=shap.Explanation.argsort.flip[:topk]
        )

        # 可视化
        shap.image_plot(shap_values, img)
        img_name = os.path.basename(image_path).split('.')[0]
        
        plt.savefig(os.path.join(output_dir, f'{img_name}_shap.pdf'))
        # plt.savefig(os.path.join(output_dir, f'{img_name}_shap.jpg'))