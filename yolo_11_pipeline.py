import os
HOME = os.getcwd()
# print(HOME)

import torch
import ultralytics
from ultralytics import YOLO
from PIL import Image
import requests
import supervision as sv
# import logging
# logging.basicConfig(level=logging.ERROR)
if __name__ == '__main__':
    # Set data location
    data_location = '/home/raad/ENToscope/EDD2020/EDD2020-YOLO'

    # Load the YOLO model
    model = YOLO('yolov9e-seg.pt') #Need to change

    # Set device to GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)  # Move model to device



    config = {
            'data': f"{data_location}/data.yaml",
            'epochs': 100,
            'patience': 50,
            'batch': 8,
            # 'imgsz': 640,
            'save': True,
            'save_period': -1,
            'imgsz': [512, 512],
            'cache': False,
            'workers': 8,
            'project': "/home/raad/ENToscope/EDD2020/EDD2020-YOLO/cyc_512/yolov9e-seg",#Need to change
            'name': "/home/raad/ENToscope/EDD2020/EDD2020-YOLO/cyc_512/yolov9e-seg/v11n",#Need to change
            'exist_ok': False,
            'pretrained': True,
            'optimizer': 'SGD',
            'verbose': True,
            'seed': 0,
            'single_cls': False,
            'rect': False,
            'cos_lr': False,
            'close_mosaic': 10,
            'resume': False,
            'val': True,
    
        }
    # Train the model
    results = model.train(**config)
    success = model.export()
