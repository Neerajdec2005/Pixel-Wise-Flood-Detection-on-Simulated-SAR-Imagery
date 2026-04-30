import segmentation_models_pytorch as smp

def get_model(encoder_weights="imagenet"):
    return smp.Unet(
        encoder_name="resnet34",      
        encoder_weights=encoder_weights,
        in_channels=2,              
        classes=1,                  
        activation=None               
    )