import os
import cv2
import pandas as pd
import torch
import torchvision.transforms as transforms

class Classifier():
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
    
if __name__ == '__main__':
    model_state_path  = os.path.join('./trained_param/mobilenetv3_small_diabetes_class_v0_best_ckpt.pt')
    classifier = Classifier(model_state_path)
    image_path = 'test.jpg'
    proba = classifier.predict(image_path)
    print(proba) # output: 0.9999999403953552
    