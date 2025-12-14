# COCO 5-Class Segmentation – Training, ONNX Export & FastAPI Inference API

This repository provides an end-to-end pipeline for training semantic segmentation models on a custom 5-class COCO dataset, exporting them to ONNX, and serving them via a FastAPI inference service.

---

## Features
- Prepare a custom COCO 5-class segmentation dataset
- Train UNet and ResNet-based segmentation models
- Export trained models to ONNX
- Serve models using a FastAPI inference API
- Run inference locally or with Docker

---

## Setup Instructions
Clone the repository:
```bash
git clone <repo-url>
cd <repo-name>
```

Create a Python virtual environment:
```bash
python -m venv venv
source venv/bin/activate
```

Install dependencies:
```bash
pip install -r requirements.txt
pip install -r requirementsForTraining.txt /Packages for training 
```


---

## Dataset Preparation and Training
Run the training script from the scripts folder:
```bash
python scripts/train_models.py
```

This script:
- Prepares the dataset if needed
- Instantiates UNet and ResNetSeg models
- Trains both models
- Saves checkpoints

---

## Export ONNX
```bash
python scripts/export_onnx.py --h 256 --w 256 --dynamic_batch
```

---

## Verify ONNX
```bash
python scripts/verify_onnx.py --model unet --h 256 --w 256
python scripts/verify_onnx.py --model resnet --h 256 --w 256
```

---

## FastAPI Inference Server
Run the API server:
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

---

## API Usage

Health Check (GET):
```bash
curl http://127.0.0.1:8000/health
```

```json
{
  "status": "ok",
  "version": "0.1.0",
  "providers": ["CPUExecutionProvider"],
  "models_loaded": {
    "unet": true,
    "resnet": true
  },
  "input_resolution": [256, 256]
}
```

Class Labels (GET):
```bash
curl http://127.0.0.1:8000/labels
```

```json
{
  "id_to_name": {
    "0": "background",
    "1": "person",
    "2": "bicycle",
    "3": "car",
    "4": "motorcycle",
    "5": "bus"
  }
}
```

Predict (POST):
Query parameter:
- model_type = unet or resnet

Form field:
- image (file)

```json
{
  "model_type": "resnet",
  "input_resolution": [256, 256],
  "num_instances": 2,
  "instances": [
    {
      "class_name": "car",
      "score": 0.76,
      "bbox": [x1, y1, x2, y2],
      "mask_rle": {
        "size": [256, 256],
        "counts": "RLESTRING"
      }
    }
  ]
}
```

---

## Docker Usage
Build the Docker image:
```bash
docker build -t coco-seg-api .
```

Run the container:
```bash
docker run --rm -p 8000:8000 coco-seg-api
```

The API endpoints are identical to the FastAPI usage above.

Docker image: obedrhan/wyseye-assessment:latest

Pull and run the image:
```bash
docker pull obedrhan/wyseye-assessment:latest
docker run --rm -p 8000:8000 obedrhan/wyseye-assessment:latest
```


## Training Steps

This project implements and compares two separate semantic segmentation 
models trained on the same dataset under identical conditions. The goal is 
to analyze architectural differences, convergence behavior, and practical 
trade-offs between a classical encoder–decoder design and a backbone-based 
segmentation model.

### 1- Dataset

- Training set: 9,079 samples
- Validation set: 1,995 samples
- Number of classes: 6 (including background)
- All models were trained and evaluated on the same splits to ensure a fair comparison.


### 2- U-Net Style Architecture

- Encoder: Stacked convolutional blocks with downsampling
- Decoder: Symmetric upsampling path implemented manually
- Skip connections: Feature maps from encoder stages are concatenated with decoder features
- Output: Per-pixel logits via a final 1×1 convolution
- Fully convolutional

### 3- ResNet-Based Segmentation Model

- Encoder: Pretrained ResNet18 (convolutional layers only)
- Decoder / Head: Custom segmentation head with:
- - Channel reduction
- - Feature aggregation
- - Bilinear upsampling to input resolution
- Output: Per-pixel logits matching the target class count
- Deeper semantic features due to residual learning
- Lower computational cost during training
- Faster convergence


### 4- Training Procedure
Both models were trained using the same training loop to ensure consistency.

Optimization Setup

- Optimizer: Adam
- Loss function: Cross-entropy loss (per-pixel)
- Device: CUDA (GPU)
- Mixed precision: Disabled for baseline comparison
- Batch size: Model-dependent (due to memory constraints)

Training Loop

1. Forward pass on training data
2. Backpropagation and parameter update
3. Validation pass (no gradient computation)
4. Metric computation on validation set
5. Logging of: 
- Training loss
- Validation loss
- Validation mean Intersection-over-Union (mIoU)

The best model checkpoint was selected based on highest validation mIoU.


### 5- Evaluation Metric

Model performance was evaluated using mean Intersection-over-Union (mIoU):

- Computed from a confusion matrix accumulated over the validation set
- Measures per-class overlap between prediction and ground truth
- Averaged across all classes

compute_miou_from_cm calculates the IoU for each class and computes their 
mean. However, bicycle class is entirely absent from the validation 
set, the denominator becomes 0. Consequently, the IoU for those classes is 
treated as 0, which drags down the overall average.

### 6- Experimental Results

Two different training configurations were evaluated to analyze convergence behavior and performance trends:

- **Short Training:** 3 epochs  
- **Extended Training:** Full training until convergence

---

U-Net Results (3 Epochs – Initial Training)

- **Best validation mIoU:** 0.2427  
- **Best epoch:** 2  
- **Total epochs:** 3  
- **Average epoch time:** ~1894 seconds  

**Observations:**
- Limited improvement within short training duration
- Slower convergence due to high computational cost
- Requires significantly more epochs to reach competitive performance

---

ResNet-Based Model Results (3 Epochs – Initial Training)

- **Best validation mIoU:** 0.4421  
- **Best epoch:** 3  
- **Total epochs:** 3  
- **Average epoch time:** ~147 seconds  

**Observations:**
- Rapid convergence within very few epochs
- Strong semantic feature extraction enabled by the pretrained backbone
- Produced visually and quantitatively strong results early in training

---

U-Net Results (Extended Training)

- **Best validation mIoU:** 0.3614  
- **Best epoch:** 5  
- **Total epochs:** 5  
- **Average epoch time:** ~1813 seconds  

**Observations:**
- Gradual and stable improvement across epochs
- No strong signs of overfitting observed
- Performance increases steadily with additional training

---

ResNet-Based Model Results (Extended Training)

- **Best validation mIoU:** 0.4941  
- **Best epoch:** 9  
- **Total epochs:** 10  
- **Average epoch time:** ~142 seconds  

**Observations:**
- Validation mIoU increased with longer training duration
- Later epochs exhibited diminishing returns
- Slight performance drop after peak mIoU suggests possible overfitting

---

Overall Observations and Interpretation

- The **ResNet-based model** achieved strong performance with very few epochs
- Short training runs produced better generalization during test-time inference
- Extended training improved validation mIoU but did not always translate to better test performance
- This behavior indicates a tendency toward **overfitting** in the ResNet-based model
- Pretrained encoders converge quickly but are more prone to overfitting on limited datasets
- **U-Net** demonstrated slower but more stable learning behavior
- Increasing the number of epochs benefits U-Net more consistently than the ResNet-based model

### 7- Comparison and Trade-offs

Performance
- ResNet-based model outperformed U-Net in terms of validation mIoU.

Convergence Behavior
- U-Net required fewer epochs but much longer per epoch.
- ResNetSeg converged faster and more consistently.

Speed vs Accuracy vs Size
- U-Net
- - Preserves fine spatial details
- - Computationally expensive
- - Slower training
- ResNet
- - Faster training
- - Better accuracy
- - More scalable

### 8- Conclusion
This experiment demonstrates that while U-Net–style architectures are 
effective for dense prediction tasks, backbone-based segmentation models 
provide a better balance between speed and accuracy for large-scale 
training scenarios.

The separation of encoder and decoder roles in the ResNet-based model 
leads to faster convergence and superior segmentation performance under 
identical training conditions.

### 9- Environment and Training Configuration
- Operating System: Windows 11
- GPU: NVIDIA GTX 1650 Ti
- IDE: JetBrains PyCharm

Training Configuration
- Model training configurations are defined in /scripts/train_models.py.
- Two separate configurations are used:
- - cfg_unet = TrainConfig(...)
- - cfg_res = TrainConfig(...)