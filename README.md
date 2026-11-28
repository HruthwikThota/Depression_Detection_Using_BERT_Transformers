## Live Project

**Live Streamlit Application:**  
https://depressiondetectionusingberttransformers-3a8tpdara6tb35ak6xnw7.streamlit.app/

**GitHub Repository:**  
https://github.com/HruthwikThota/Depression_Detection_Using_BERT_Transformers

**Hugging Face Model:**  
https://huggingface.co/funny007/depression-detection-bert

### Project Resources

- **Live Demo:** Try the BERT text classifier and conditional meme playback.
- **Source Code:** Explore the application code and project files.
- **Training Notebook:** Review the complete Kaggle model development and evaluation workflow.
- **Trained Model:** Access the fine-tuned BERT model hosted on Hugging Face.
# Depression Text Classification Using BERT Transformers

## 1. Project Overview

This project focuses on classifying text into two categories, Non-Depression and Depression, using a fine-tuned BERT (Bidirectional Encoder Representations from Transformers) model.

The project uses a Reddit text dataset containing user-generated posts. BERT learns contextual relationships between words and uses them to classify text according to the labels provided in the dataset.

The trained model is integrated into an interactive Streamlit web application. Users enter text and receive a predicted class, probability scores, and a corresponding meme video.

**The application is designed as an educational NLP demonstration. It is not a clinical depression detection or diagnostic system.**

## 2. Project Objectives

- Build a binary text classification model using BERT Transformers.
- Understand contextual text representations using pretrained language models.
- Fine-tune BERT on a labelled Reddit dataset.
- Evaluate model performance using classification metrics.
- Host the trained model on Hugging Face.
- Develop an interactive Streamlit application.
- Connect model predictions to conditional video playback.

## 3. Dataset Information

**Dataset:** Depression Dataset Reddit Cleaned

**File:** `depression_dataset_reddit_cleaned.csv`

**Dataset shape before duplicate removal:** 7,731 rows and 2 columns.

**Dataset shape after duplicate removal:** 7,650 rows and 2 columns.

**Features:**

| Column | Description |
|---|---|
| `clean_text` | Cleaned Reddit text |
| `is_depression` | Target classification label |

**Target labels:**

| Label | Category |
|---|---|
| 0 | Non-Depression |
| 1 | Depression |

### Dataset distribution after duplicate removal

| Class | Percentage |
|---|---:|
| Non-Depression | 50.84% |
| Depression | 49.16% |

The dataset has a relatively balanced class distribution.

## 4. Data Preprocessing

The following preprocessing and data inspection steps were performed:

1. Imported the dataset using Pandas.
2. Inspected the dataset structure and data types.
3. Checked missing values.
4. Identified duplicate text records.
5. Checked for duplicate texts with conflicting labels.
6. Removed duplicate text records.
7. Examined the target class distribution.
8. Separated input text and target labels.
9. Divided the dataset into training and testing sets using stratified sampling.

**Duplicate handling:**

- Duplicate text records identified: 134 rows.
- Duplicate texts with conflicting labels: 0.
- Final dataset size: 7,650 records.
- Remaining duplicate records: 0.

## 5. Train, Validation and Test Split

The dataset was divided using an 80:20 stratified train-test split.

| Dataset | Records |
|---|---:|
| Training and validation pool | 6,120 |
| Testing | 1,530 |

The training portion was further divided into training and validation sets.

| Dataset | Records |
|---|---:|
| Training | 5,508 |
| Validation | 612 |
| Testing | 1,530 |

The test dataset was kept separate during training and validation.

## 6. BERT Model Architecture

**Model:** `bert-base-uncased`

BERT is a Transformer-based language model developed by Google.

It uses a bidirectional attention mechanism to understand words based on their surrounding context.

### Main components

**1. Tokenization**

The BERT tokenizer converts input text into tokens and corresponding token IDs.

**2. Input Embeddings**

BERT combines token embeddings, positional embeddings and segment embeddings to represent the input sequence.

**3. Transformer Encoder**

The encoder uses multi-head self-attention and feed-forward neural network layers to learn contextual relationships.

**4. Classification Head**

A sequence classification layer uses the BERT representation to predict one of the two target classes.

### Model configuration

| Parameter | Value |
|---|---|
| Pretrained model | BERT Base Uncased |
| Number of classes | 2 |
| Maximum sequence length | 128 |
| Optimizer | AdamW |
| Loss function | CrossEntropyLoss |
| Learning rate | 0.00002 |
| Batch size | 16 |
| Epochs | 3 |
| Weight decay | 0.01 |
| Hardware | NVIDIA Tesla T4 GPU |

## 7. Model Training

The pretrained BERT model was fine-tuned using the labelled Reddit dataset.

During training:

- Input text was tokenized.
- Token IDs and attention masks were generated.
- The model predicted class probabilities.
- Cross-entropy loss measured prediction errors.
- AdamW updated the model parameters.
- Validation loss and validation accuracy were monitored after each epoch.

### Training results

| Epoch | Training Loss | Validation Loss | Validation Accuracy |
|---|---:|---:|---:|
| 1 | 0.1274 | 0.0666 | 97.71% |
| 2 | 0.0361 | 0.0912 | 97.06% |
| 3 | 0.0173 | 0.0926 | 97.06% |

**Best checkpoint:** Epoch 1.

Epoch 1 achieved the lowest validation loss. Validation loss increased in the following epochs while training loss continued to decrease, indicating overfitting.

The best checkpoint was restored before final testing.

## 8. Model Evaluation

The restored model was evaluated using the untouched test dataset containing 1,530 records.

### Final evaluation metrics

| Metric | Score |
|---|---:|
| Accuracy | 97.97% |
| Precision | 99.32% |
| Recall | 96.54% |
| F1-score | 97.91% |

The precision, recall and F1-score above refer to the Depression class (label 1).

### Classification report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Non-Depression | 0.9675 | 0.9936 | 0.9803 | 778 |
| Depression | 0.9932 | 0.9654 | 0.9791 | 752 |
| Macro Average | 0.9803 | 0.9795 | 0.9797 | 1,530 |
| Weighted Average | 0.9801 | 0.9797 | 0.9797 | 1,530 |

### Confusion Matrix

| Actual / Predicted | Non-Depression | Depression |
|---|---:|---:|
| Non-Depression | 773 | 5 |
| Depression | 26 | 726 |

**Interpretation:**

- True Negative: 773
- False Positive: 5
- False Negative: 26
- True Positive: 726

The model correctly classified 1,499 out of 1,530 test records.

## 9. Model Hosting

The trained BERT model is hosted on Hugging Face.

**Hugging Face Model Repository:**

https://huggingface.co/funny007/depression-detection-bert

The repository contains:

| File | Purpose |
|---|---|
| `config.json` | Model configuration |
| `model.safetensors` | Fine-tuned model weights |
| `tokenizer.json` | Tokenizer vocabulary and configuration |
| `tokenizer_config.json` | Tokenizer settings |

The Streamlit application loads the model directly from Hugging Face using:

```python
AutoTokenizer.from_pretrained(MODEL_ID)

AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
```

The model is cached during application execution to avoid repeated downloads.

## 10. Streamlit Web Application

The trained model is integrated into an interactive web application built using Streamlit.

### Main application features

**1. Text Input**

Users enter their own text or select from predefined sample inputs.

**2. BERT Classification**

The application sends the input text to the trained BERT model and obtains the predicted class.

**3. Prediction Results**

The application displays:

- Predicted classification.
- Predicted class probability.
- Non-Depression probability.
- Depression probability.

**4. Conditional Meme Video Playback**

The application displays a different video depending on the predicted class.

| Model Prediction | Video |
|---|---|
| Depression | `depressed.mp4` |
| Non-Depression | `not_depressed.mp4` |

The videos are stored in the GitHub repository under the `videos/` directory.

The application supports autoplay, looping and video controls, subject to browser playback restrictions.

**5. Model Performance Dashboard**

The interface displays the model's test accuracy, precision, recall and F1-score.

**6. Interactive Interface**

The application includes a custom dark-themed interface, sample buttons, animated elements and a probability visualization.

## 11. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| PyTorch | Deep learning framework |
| BERT | Transformer-based language model |
| Hugging Face Transformers | Tokenization and model loading |
| Hugging Face Hub | Trained model hosting |
| Streamlit | Interactive web application |
| HTML and CSS | Interface styling |
| Pandas | Dataset processing |
| NumPy | Numerical operations |
| Scikit-learn | Data splitting and evaluation |
| Matplotlib | Data visualization |
| Seaborn | Confusion matrix visualization |
| Kaggle | Model training environment |
| NVIDIA Tesla T4 | GPU acceleration |
| GitHub | Source code and project version control |

## 12. Repository Structure

```text
Depression_Detection_Using_BERT_Transformers/
│
├── app.py
├── requirements.txt
├── README.md
├── LICENSE
│
├── depression-detection-using-bert-transformers.ipynb
│
└── videos/
    ├── depressed.mp4
    ├── not_depressed.mp4
    └── .gitkeep
```

The trained model weights are hosted separately on Hugging Face.

## 13. Run the Project Locally

### Step 1: Clone the repository

```bash
git clone https://github.com/HruthwikThota/Depression_Detection_Using_BERT_Transformers.git
```

### Step 2: Open the project directory

```bash
cd Depression_Detection_Using_BERT_Transformers
```

### Step 3: Create a virtual environment

```bash
python -m venv venv
```

### Step 4: Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### Step 5: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Streamlit application

```bash
streamlit run app.py
```

The application opens in your browser.

The first launch downloads the public model from Hugging Face.

## 14. Deployment Architecture

The project uses three main platforms.

```text
                User Input
                    |
                    v
             Streamlit App
                    |
                    v
             BERT Tokenizer
                    |
                    v
          Fine-tuned BERT Model
             (Hugging Face)
                    |
                    v
             Text Prediction
                    |
          +---------+---------+
          |                   |
          v                   v
     Depression          Non-Depression
          |                   |
          v                   v
   depressed.mp4        not_depressed.mp4
          |                   |
          +---------+---------+
                    |
                    v
             Display Result
```

**Platform responsibilities:**

- Kaggle: Model training and experimentation.
- Hugging Face: Trained model hosting.
- GitHub: Source code, notebook and video files.
- Streamlit Community Cloud: Application deployment.

## 15. Limitations

- The dataset contains Reddit posts and its labels may not represent the general population.
- Text classification depends on the patterns learned from the training data.
- Sarcasm, context, ambiguity and writing style can affect predictions.
- High test accuracy does not establish clinical validity.
- Model probabilities are not calibrated clinical risk scores.
- The model is not suitable for medical diagnosis or treatment decisions.
- Predictions may be incorrect, including false-negative predictions.

## 16. Future Improvements

- Experiment with different Transformer architectures.
- Evaluate the model on additional independent datasets.
- Perform systematic hyperparameter tuning.
- Improve robustness to sarcasm and ambiguous language.
- Study model explainability and attention visualizations.
- Improve inference speed and application performance.
- Evaluate model fairness and potential dataset bias.

## 17. Responsible Use Disclaimer

This project is developed for educational and academic purposes.

It classifies Reddit text according to the labels in the training dataset. It does not diagnose depression, determine whether a person has a mental health condition, or replace an assessment by a qualified mental-health professional.

The displayed prediction and probability scores should not be interpreted as a person's mental health status.

## 18. Author

**Hruthwik Thota**

GitHub: https://github.com/HruthwikThota

Hugging Face: https://huggingface.co/funny007

---

**Project:** Depression Text Classification Using BERT Transformers

**Domain:** Natural Language Processing (NLP) and Deep Learning

**Model:** BERT Base Uncased

**Framework:** PyTorch and Hugging Face Transformers
