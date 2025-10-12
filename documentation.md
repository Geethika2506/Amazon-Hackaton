ML Challenge 2025: Smart Product Pricing Solution Template
Team Name: Techsquad
 Team Members: k.Geethika Reddy,N.Bose Nandan, Dhanush reddy
 Submission Date: October 11,2025
 
1.Executive Summary:
We designed a simple yet efficient model that predicts product prices using both text descriptions and images. Our solution focuses on being pragmatic and efficient. It scans the product's text information, i.e., quantity and description, and also checks the images to identify visual signals such as material or brand. For efficient processing on large datasets, we download images in parallel and use caching to avoid delays. We combine the text features (from SBERT) and image features (from EfficientNet) at an early stage using a plain MLP network and utilize an ensemble of three models to get stable results. It all is within the 8B parameter budget and consists only of open-source components under Apache 2.0 or MIT licenses. The predictions are always positive values and are compared to SMAPE.
2. Methodology Overview:
Problem Analysis:
We were challenged to predict the cost of a product from both its description and picture. Prices are determined by numerous factors like brand name, quality of materials, and quantity sold in conjunction. We examined the 75,000 training samples and saw patterns: for instance, items with longer descriptions or glittery, high-end-appearance pictures were pricier. We were also plagued by delayed downloading of images, missing pictures, and price distribution skewness. We addressed these by parallel downloading, imputing missing images with zero vectors, and applying a log transformation to the prices. The test set contains 75,000 items, and our predictions are submitted as positive float prices in CSV format, tested using SMAPE.
Data Preprocessing and Feature Engineering
Text Preprocessing: We preprocessed the text by removing unwanted characters and lowering case. We also extracted the item pack quantity (IPQ) via regex and added minor spelling variations to enhance diversity. Then we built semantic embeddings in order to preserve meaning.
Image Processing: Images were loaded in parallel (10 threads), resized to 224x224, normalized, and lightly augmented with flips and brightness. Zero-filled missing images. We also experimented with OCR for more text from images.
Auxiliary Features: We created a small dataset of extra features like IPQ, text length, and image brightness statistics, scaled for training.
Feature Fusion and Target Prep: Features were concatenated to a 1669-dimensional vector and fed through an MLP. Prices were log-scaled for stable training and brought back to positive floats for prediction.
Efficiency: The pipeline can process 75k samples on a single GPU in about 2–4 hours with chunked loading, caching, and batch processing.

Training and Optimization:
We trained the model with Huber loss to handle outliers, using AdamW optimizer and cosine learning rate scheduler. Early stopping was applied in order to prevent overfitting. We trained three models with different seeds and took their average outputs for better stability. The models were then quantized to FP16 for saving resources without affecting accuracy after training.
3. Model Architecture:
Overview:
Our system treats text and images separately, embeds them, and then combines them with a small set of auxiliary features. A shallow MLP estimates the price from these merged features. For example, if the text is "luxury watch" and the image looks shiny, the model estimates a higher price.
Simplified Flow:
Text Input -> Clean & Tokenise -> SBERT (384D)
Image Input -> Download & Preprocess -> EfficientNet-B0 (1280D)
Aux Features -> Scale -> 5D
All Features Concatenated (1669D) -> MLP -> Log Price -> Positive Price
Components:
Text Pipeline: Clean text, extract pack quantity, carry out light synonym replacement, and encode with SBERT.

Image Pipeline: Download in parallel, resize, normalise, augment lightly, and extract features using EfficientNet-B0.

MLP: Pass the concatenated 1669D vector in and output the price with 2 hidden layers with ReLU and dropout.
4. Model Performance:
Validation:
SMAPE: 18.5% on 20% holdout
Other statistics: MAE=12.34, RMSE=15.67, R²=0.72
Text-only: 25% SMAPE
Image-only: 28% SMAPE
Multimodal: 18.5% SMAPE (8% improvement)
Ensemble reduced variance by 12%.
Error Analysis:
The model is worst for high-end products with bad images, and it works well with quantity pricing. IPQ parsing improved precision by 5%. Overfitting doesn't indicate any sign.
Conclusion:
Our model effectively combines text and image inputs to make precise price predictions. It is inexpensive, complies with all competition policies, and has good performance without external data. The pipeline is scalable and robust, and there are observations about the need for auxiliary features and dealing with missing images with care. Further development could include using CLIP for better alignment or advanced OCR to reduce SMAPE further.

