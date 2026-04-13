import os
import torch
import torch.onnx
import config
from models.localiser import ResNet34UNet
from models.damage_classifier import SiameseResNet34UNet

def export_localizer(ckpt_path, output_path):
    print(f"Exporting Localizer to {output_path}...")
    model = ResNet34UNet(n_classes=1)
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location='cpu'))
    model.eval()

    dummy_input = torch.randn(1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    torch.onnx.export(model, dummy_input, output_path,
                      opset_version=12,
                      input_names=['input'],
                      output_names=['output'],
                      dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}})
    print("Localizer export complete.")

def export_classifier(ckpt_path, output_path):
    print(f"Exporting Siamese Damage Classifier to {output_path}...")
    model = SiameseResNet34UNet(n_classes= config.NUM_CLASSES if hasattr(config, 'NUM_CLASSES') else 5)
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location='cpu'))
    model.eval()

    dummy_input_pre = torch.randn(1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    dummy_input_post = torch.randn(1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    
    torch.onnx.export(model, (dummy_input_pre, dummy_input_post), output_path,
                      opset_version=12,
                      input_names=['input_pre', 'input_post'],
                      output_names=['output'],
                      dynamic_axes={'input_pre': {0: 'batch_size'}, 'input_post': {0: 'batch_size'}, 'output': {0: 'batch_size'}})
    print("Classifier export complete.")

if __name__ == "__main__":
    localizer_ckpt = os.path.join(config.CHECKPOINT_PATH, "stage1_localizer_best.pth")
    classifier_ckpt = os.path.join(config.CHECKPOINT_PATH, "stage2_damage_best.pth")
    
    os.makedirs("models/onnx", exist_ok=True)
    
    export_localizer(localizer_ckpt, "models/onnx/localizer.onnx")
    export_classifier(classifier_ckpt, "models/onnx/classifier.onnx")
