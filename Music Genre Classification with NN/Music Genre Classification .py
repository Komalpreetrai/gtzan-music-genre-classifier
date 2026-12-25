#                                       Music Genre Classification with Neural Networks (GTZAN)
#You work as an AI engineer for a music-streaming platform (think Spotify, Apple Music). The content team needs an automated system to classify songs into genres from their audio features - useful for automatic playlist generation, recommendation, content discovery and mood-based selection.
#The goal: build a neural-network classifier that predicts the **music genre** from audio features extracted from 30-second clips, across 10 genres.

#                                                       Dataset

#Dataset: GTZAN - Music Genre Classification -[Kaggle](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification)
#Size: 1,000 tracks (100 per genre) x 30 seconds each
#Features: 57 audio features extracted with Librosa (means and variances of chroma, spectral centroid/bandwidth/rolloff, zero-crossing rate, tempo, MFCCs, spectral contrast, etc.)

#                                                    Genres (10 classes)
#'blues', 'classical', 'country', 'disco', 'hiphop', 'jazz', 'metal', 'pop', 'reggae', 'rock'

#                                             Audio Feature Groups (57 total)
#1.Spectral-chroma(12),spectral centroid(2),spectral bandwidth(2),rolloff(2)
#2.Rythmic-tempo(1),zero-crossing rate(2)
#3.Timbral-MFCCs(mean/var of 13 coefficients),spectral contrast
#4.Metadata-clip length

#STANDARD Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import random #it generates pseudo-random number.
import warnings #it will control the visibility of warning messages.
import itertools #it creates highly efficient iterators for data looping.
warnings.filterwarnings('ignore') #it will suppress the alerts to keep our console output clean.

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

#Preprocessing data and models
from sklearn.preprocessing import StandardScaler,LabelEncoder,MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,confusion_matrix,classification_report)

import os
os.environ['TF_ENABLE_ONEDNN_OPTS']='0'
#Deep Learning
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers,regularizers
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense,Dropout
from tensorflow.keras.optimizers import SGD,RMSprop,Adam
from tensorflow.keras.callbacks import EarlyStopping,ModelCheckpoint,ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical

#random seeds for reproducibility
seed=42
np.random.seed(seed)
tf.random.set_seed(seed)

def plot_training_history_classification(history,title="Training History"): #'history' here holds the recorded training data 
    """Plot training and validation metrics for classification"""
    fig,axes=plt.subplots(1,2,figsize=(14,5))
    #LOSS
    axes[0].plot(history.history['loss'],label="Training Loss")
    if 'val_loss' in history.history:
        axes[0].plot(history.history['val_loss'],label="Validation Loss")
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Categorical crossentropy')
    axes[0].set_title(f'{title}-Loss')
    axes[0].legend()
    axes[0].grid(True)

    #ACCURACY -this section visualizes the model's error rate(loss) over time.Lower loss means better performance.
    axes[1].plot(history.history['accuracy'],label="Training Accuracy")
    if 'val_accuracy' in history.history:
        axes[1].plot(history.history['val_accuracy'],label="Validation Accuracy") 
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title(f'{title}-Accuracy')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.show()

def evaluate_classifier(model,X_test,y_test,class_names,model_name="Model"):
    """Comprehensive Classifier Evaluation"""
    pred_probs=model.predict(X_test,verbose=0)
    pred=np.argmax(pred_probs,axis=1)

    acc=accuracy_score(y_test,pred)

    print(f"\n{'='*60}")
    print(f"{model_name} Evaluation")
    print(f"{'='*60}")
    print(f"Accuracy:{acc:.4f} ({acc*100:.2f}%)")
    print(f"{'='*60}\n")
    print(classification_report(y_test,pred,target_names=class_names))

    return{'Accuracy':acc,'Predictions':pred,'Probabilities':pred_probs}

def plot_confusion_matrix_custom(y_true,y_pred,class_names,normalize=False):
    """Plot confusion matrix with customization."""
    cm=confusion_matrix(y_true,y_pred)

    if normalize:
        cm=cm.astype('float')/cm.sum(axis=1)[:,np.newaxis]
        fmt='.2%'
        title='Normalized Confusion Matrix'
    else:
        fmt='d'
        title='Confusion Matrix'

    plt.figure(figsize=(12,10))
    sns.heatmap(cm,annot=True,fmt=fmt,cmap='Blues',xticklabels=class_names,yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(title)
    plt.tight_layout()
    plt.show()

# Part 1: Data exploration and preprocessing
## 1.1 Load and inspect the data

from pathlib import Path
candidates=[Path("./Data"),Path("."),Path("/Kaggle/input")]
csv_path=next(
    (p for base in candidates if base.exists() for p in base.rglob("features_30_sec.csv")),
    None,
)
assert csv_path is not None,(
    "features_30_sec.csv not found. On Kaggle, attach the 'GTZAN Dataset - Music "
    "Genre Classification' dataset (andradaolteanu/gtzan-dataset-music-genre-classification)."
)

df=pd.read_csv(csv_path)
print("Dataset shape:",df.shape)

print("\nBasic statistics:")
print(df.describe())

#Missing values
print("Missing-value counts:")
missing_counts=df.isnull().sum()
missing_percentage=(df.isnull().sum()/len(df))*100
missing_df=pd.DataFrame({
    'Missing_Count':missing_counts,
    'Percentage':missing_percentage
})
print(missing_df[missing_df['Missing_Count']>0].sort_values('Percentage',ascending=False))

## 1.2 Target-variable analysis
#Target column ('label' in GTZAN,sometimes 'genre')

target_col='label'
if target_col not in df.columns:
    target_col='genre'

print(f"Target Column:{target_col}")
print(f"\nNumber of Classes:{df[target_col].nunique()}")
print(f"\nClass Distribution:")
class_counts=df[target_col].value_counts().sort_index()
print(class_counts)

#visualize class distribution
fig,axes=plt.subplots(1,2,figsize=(16,6))

#bar plot
class_counts.plot(kind='bar',ax=axes[0],color='steelblue',edgecolor='black')
axes[0].set_xlabel('Genre')
axes[0].set_ylabel('Number of Samples')
axes[0].set_title('Class Distribution')
axes[0].tick_params(axis='x',rotation=45)

#pie chart
axes[1].pie(class_counts.values,labels=class_counts.index,autopct='%1.1f%%',startangle=90)
axes[1].set_title('Genre distribution (percentages)')

plt.tight_layout()
plt.show()

#checking class imbalance
print("\nClass-balance analysis:")
min_samples=class_counts.min()
max_samples=class_counts.max()
imbalance_ratio=max_samples-min_samples
print(f"Min samples:{min_samples}")
print(f"Max samples:{max_samples}")
print(f"Imbalance ratio:{imbalance_ratio:.2f}")

if imbalance_ratio >1.5:
    print("⚠️  The dataset is imbalanced. Consider class weights or resampling.")
else:
    print("✓ The dataset is reasonably balanced.")


## 1.3 Exploratory Data Analysis (EDA)
### Audio-feature analysis

#Feature columns (excluding metadata like filename,label)
metadata_cols=['filename','label','genre']
feature_cols=[col for col in df.columns if col not in metadata_cols]

print(f"Number of audio features:{len(feature_cols)}")
print("\nFeature categories:")

#Categorize features
mfcc_features=[col for col in feature_cols if 'mfcc' in col.lower()]
chroma_features=[col for col in feature_cols if 'chroma' in col.lower()]
spectral_features=[col for col in feature_cols if any(x in col.lower()for x in ['spectral','rolloff','centroid'])]
temporal_features=[col for col in feature_cols if any(x in col.lower()for x in['zero_crossing','tempo'])]

print(f"MFCC features: {len(mfcc_features)}")
print(f"Chroma features: {len(chroma_features)}")
print(f"Spectral features: {len(spectral_features)}")
print(f"Temporal features: {len(temporal_features)}")
print(f"Other features:{len(feature_cols)-len(mfcc_features)-len(spectral_features)-len(temporal_features)}")

#Correlation matrix of the audio features
sample_features=feature_cols[:20] #First 20 features for visualization
plt.figure(figsize=(14,10))
correlation_matrix=df[sample_features].corr()
sns.heatmap(correlation_matrix,annot=False,cmap='coolwarm',center=0,square=True,linewidths=0.5,cbar_kws={"shrink":0.8})
plt.title('Audio-feature correlation matrix(sample)')
plt.tight_layout()
plt.show()

#Identify highly correlated features
high_corr_pairs=[]
for i in range(len(correlation_matrix.columns)):
    for j in range(i+1,len(correlation_matrix.columns)):
        if abs(correlation_matrix.iloc[i, j])>0.9:
            high_corr_pairs.append((
                correlation_matrix.columns[i],
                correlation_matrix.columns[j],
                correlation_matrix.iloc[i, j]
            ))

if high_corr_pairs:
    print(f"\nFound {len(high_corr_pairs)} highly correlated feature pairs (|r|>0.9):")
    for feat1,feat2,corr in high_corr_pairs[:5]:
        print(f" {feat1} <-> {feat2}: {corr:.3f}")

###1.4Preprocessing
#Missing values-there are no missing values.
df_clean = df.copy()

# Drop rows where the target is missing
df_clean = df_clean.dropna(subset=[target_col])

# Mean imputation for features (defensive; not needed here)
for col in feature_cols:
    if df_clean[col].isnull().sum() > 0:
        df_clean[col].fillna(df_clean[col].mean(), inplace=True)

print(f"Dataset shape after cleaning: {df_clean.shape}")
print(f"Rows removed: {len(df) - len(df_clean)}")
print(f"Remaining missing values: {df_clean.isnull().sum().sum()}")

###FEATURE ENGINEERING
#A brightness_ratio feature is added- the ratio of rolloff to spectral bandwidth,describing the relative "brightness" of the audio.

#Spectral contrast ratio
if 'spectral_centroid_mean' in df_clean.columns and 'spectral_rolloff_mean' in df_clean.columns:
    df_clean['spectral_contrast_ratio']=(df_clean['spectral_rolloff_mean']/
                                         (df_clean['spectral_centroid_mean']+1))
    
#MFCC statistics if individual MFCCs are available
mfcc_cols=[col for col in df_clean.columns if 'mfcc' in col.lower() and col != 'mfcc_mean']
if len(mfcc_cols)>5:
    df_clean['mfcc_std']=df_clean[mfcc_cols[:10]].std(axis=1)
    df_clean['mfcc_range']=df_clean[mfcc_cols[:10]].max(axis=1)-df_clean[mfcc_cols[:10]].min(axis=1)

#Relative "brightness": rolloff/bandwidth
if 'rolloff_mean' in df_clean.columns and 'spectral_bandwidth_mean' in df_clean.columns:
    df_clean['brightness_ratio']=df_clean['rolloff_mean'] / (df_clean['spectral_bandwidth_mean']+1)
print("Features after engineering:",df_clean.shape[1])

#Separate features and target
X=df_clean[feature_cols +[col for col in df_clean.columns if col not in df.columns and col != target_col]]
y=df_clean[target_col]
#Encode labels
le=LabelEncoder()
y_encoded=le.fit_transform(y)
print("Label Encoding:")
for idx,genre in enumerate(le.classes_):
    print(f" {genre}: {idx}")

#Class Information 
num_classes=len(le.classes_)
class_names=le.classes_
print(f"\nNumber of classes:{num_classes}")
print(f"Number of features:{X.shape[1]}")
print(f"Total samples: {len(X)}")

#First split: 70% train,30% temporary
X_train,X_temp,y_train,y_temp=train_test_split(X,y_encoded,test_size=0.3,random_state=seed,stratify=y_encoded)

#Second split: temporary into validation(50%) and test(50%)
X_val,X_test,y_val,y_test=train_test_split(X_temp,y_temp,test_size=0.5,random_state=seed,stratify=y_temp)

print("Data Splits:")
print(f"Training set: {X_train.shape[0]} samples ({X_train.shape[0]/len(X)*100:.1f}%)")
print(f"Validation set:{X_val.shape[0]} samples ({X_val.shape[0]/len(X)*100:.1f}%)")
print(f"Test set:{X_test.shape[0]} samples ({X_test.shape[0]/len(X)*100:.1f}%)")

#check stratification 
print("\n Class distribution across splits:")
for split_name,split_data in [('Training',y_train),('Validation',y_val),('Test',y_test)]:
    unique,counts=np.unique(split_data,return_counts=True)
    percentages=counts/len(split_data)*100
    print(f"\n{split_name}:")
    for cls,pct in zip(unique,percentages):
        print(f" {class_names[cls]}: {pct:.1f}%")

###Feature Scaling
#MinMax normalization (0-1)
scaler=MinMaxScaler()
#Fit only on training data
X_train_scaled=scaler.fit_transform(X_train)
X_val_scaled=scaler.transform(X_val)
X_test_scaled=scaler.transform(X_test)

print("MinMax normalization done!")
print(f"Min (train): {X_train_scaled.min():.4f}   Max (train): {X_train_scaled.max():.4f}")
print(f"Min (test):  {X_test_scaled.min():.4f}    Max (test): {X_test_scaled.max():.4f}")

###One-hot encoding of labels
#it will encode labels for the neural-network models.
y_train_cat=to_categorical(y_train,num_classes)
y_val_cat=to_categorical(y_val,num_classes)
y_test_cat=to_categorical(y_test,num_classes)

print(f"One-hot encoded label shape: {y_train_cat.shape}")
print(f"Example: label {y_train[0]} ({class_names[y_train[0]]})->{y_train_cat[0]}")

#         PART_2                              **BASELINE MODELS**
#simple baselines

#Baseline 1:majority-class prediction
from collections import Counter
most_common_class=Counter(y_train).most_common(1)[0][0]
majority_pred=np.full(len(y_test),most_common_class)
majority_acc=accuracy_score(y_test,majority_pred)
print("Baseline 1: Majority-class Prediction")
print(f"Accuracy:{majority_acc:.4f} ({majority_acc*100:.2f}%)")

#Baseline 2:logistic regression
lr=LogisticRegression(max_iter=1000,random_state=seed)
lr.fit(X_train_scaled,y_train)
lr_pred=lr.predict(X_test_scaled)
lr_acc=accuracy_score(y_test,lr_pred)
print("\nBaseline 2: Logistic regression")
print(f" Accuracy:{lr_acc:.4f} ({lr_acc*100:.2f}%)")

#Baseline 3:random forest
rf=RandomForestClassifier(n_estimators=100,random_state=seed,n_jobs=-1)
rf.fit(X_train_scaled,y_train)
rf_pred=rf.predict(X_test_scaled)
rf_acc=accuracy_score(y_test,rf_pred)
print("\nBaseline 3:Random Forest")
print(f" Accuracy:{rf_acc:.4f} ({rf_acc*100:.2f}%)")

#Summary table
baseline_results=pd.DataFrame({
    'Model':['Majority Class','Logistic Regression','Random Forest'],
    'Accuracy':[majority_acc,lr_acc,rf_acc]})
print("\n" + "="*50)
print("="*50)
print(baseline_results)
#Random forest detailed report
print("\nRandom Forest-Detailed Report:")
print(classification_report(y_test,rf_pred,target_names=class_names))

#A Simple Neural Network
def create_simple_classifier(input_dim,num_classes):
    """
    Simple feedforward network for classification:
    Input ->Dense(128) ->Dense(64) ->softmax output 
    """
    model=keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(128,activation='relu'),
        keras.layers.Dense(64,activation='relu'),
        keras.layers.Dense(num_classes,activation='softmax')
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

#Build the model
input_dim=X_train_scaled.shape[1]
simple_nn=create_simple_classifier(input_dim,num_classes)
print("Simple neural network architecture:")
simple_nn.summary()
history=simple_nn.fit(X_train_scaled,y_train_cat,validation_data=(X_val_scaled,y_val_cat),
                      epochs=50,batch_size=32,verbose=1)
test_results=evaluate_classifier(simple_nn,X_test_scaled,y_test,class_names)
test_results

#Compare the simple network against the baselines
nn_acc=test_results["Accuracy"]
comparison_df=baseline_results.copy()
comparison_df.loc[len(comparison_df)]=["Simple neural network",nn_acc]
print(comparison_df)

plot_training_history_classification(history)
plot_confusion_matrix_custom(y_true=y_test,y_pred=test_results['Predictions'],class_names=class_names,
                             normalize=True)

#                      Part 3: Architecture exploration and problem detection

def build_architecture_classifier(input_dim,num_classes,units,activation="relu"):
    model=keras.Sequential()
    model.add(keras.layers.Input(shape=(input_dim,)))

    for u in units:
        model.add(keras.layers.Dense(u,activation=activation))
    model.add(keras.layers.Dense(num_classes,activation="softmax"))

    #Optimizer,loss and metrics fixed (not part of this search)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3),
                  loss="categorical_crossentropy",
                  metrics=["accuracy"])
    return model

#Different architectures (only layers and neurons vary here)
architectures=[
    {"name": "Arch_1_small_relu","units":[64],"activation":"relu","epochs":40,"batch_size":32},
    {"name": "Arch_2_medium_relu","units":[128,64],"activation":"relu","epochs":40,"batch_size":32},
    {"name": "Arch_3_deep_relu","units":[256,128,64],"activation":"relu","epochs":50,"batch_size":32},
    {"name": "Arch_4_medium_tanh","units":[128,64],"activation":"tanh","epochs":40,"batch_size":32},
    {"name": "Arch_5_wide_relu","units":[256,256],"activation":"relu","epochs":50,"batch_size":32},
    #Shallow but very wide
    {"name": "Arch_6_shallow_big_relu","units":[512],"activation":"relu","epochs":40,"batch_size":32},
    #very deep
    
    {"name": "Arch_7_very_deep_relu","units":[512,256,128,64],"activation":"relu","epochs":60,"batch_size":32}
]
results_arch=[]
histories_arch={}
models_arch={}

for cfg in architectures:
    print("="*70)
    print(f"Training architecture:{cfg['name']}")
    print(f"Hidden layers:{cfg['units']},activation:{cfg['activation']}")

model=build_architecture_classifier(
    input_dim=X_train_scaled.shape[1],
    num_classes=num_classes,
    units=cfg["units"],
    activation=cfg["activation"]
)

history=model.fit(
    X_train_scaled,y_train_cat,
    validation_data=(X_val_scaled,y_val_cat),
    epochs=cfg["epochs"],
    batch_size=cfg["batch_size"],
    verbose=0
)

#Store model and history for later analysis/plots
histories_arch[cfg["name"]]=history
models_arch[cfg["name"]]=model

#Learning curves
plot_training_history_classification(history,title=cfg["name"])

#Train/val/test accuracy
train_probs=model.predict(X_train_scaled,verbose=0)
val_probs=model.predict(X_val_scaled,verbose=0)
test_probs=model.predict(X_test_scaled,verbose=0)

y_train_pred=np.argmax(train_probs,axis=1)
y_val_pred=np.argmax(val_probs,axis=1)
y_test_pred=np.argmax(test_probs,axis=1)

train_acc=accuracy_score(y_train,y_train_pred)
val_acc=accuracy_score(y_val,y_val_pred)
test_acc=accuracy_score(y_test,y_test_pred)

results_arch.append({
    "name":cfg["name"],
    "units":cfg["units"],
    "activation":cfg["activation"],
    "epochs":cfg["epochs"],
    "batch_size":cfg["batch_size"],
    "train_acc":train_acc,
    "val_acc":val_acc,
    "test_acc":test_acc
})

#Summary table sorted by validation accuracy
results_arch_df=pd.DataFrame(results_arch).sort_values(
    "val_acc",ascending=False
).reset_index(drop=True)

print("\nArchitecture-exploration results (sorted by val_acc):")
print(results_arch_df)

# Part 4: Regularization techniques
def build_wide_model_regularized(input_dim,
                                 num_classes,
                                 reg_type="none",
                                 l2_lambda=1e-3,
                                 dropout_rate=0.3):
    if reg_type in ["l2","l2+dropout"]:
        kernel_reg=keras.regularizers.l2(l2_lambda)
    else:
        kernel_reg=None

    model=keras.Sequential()
    model.add(keras.layers.Input(shape=(input_dim,)))

    #Hidden layer 1
    model.add(keras.layers.Dense(256,activation="relu",kernel_regularizer=kernel_reg))
    if reg_type in ["dropout","l2+dropout"]:
        model.add(keras.layers.Dropout(dropout_rate))

    #Hidden layer 2
    model.add(keras.layers.Dense(256,activation="relu",kernel_regularizer=kernel_reg))
    if reg_type in ["dropout","l2+dropout"]:
            model.add(keras.layers.Dropout(dropout_rate))

    # Output layer
    model.add(keras.layers.Dense(num_classes, activation="softmax"))
    
    # Same training config as before
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
        )
    return model
    
    
# Configurations to test
reg_configs = [
    {"name": "Baseline_no_reg", "reg_type": "none", "l2_lambda": 0.0, "dropout_rate": 0.0},
    {"name": "L2_1e-3", "reg_type": "l2", "l2_lambda": 1e-3, "dropout_rate": 0.0},
    {"name": "Dropout_0.3", "reg_type": "dropout", "l2_lambda": 0.0, "dropout_rate": 0.3},
    {"name": "L2_1e-4_plus_Dropout_0.3", "reg_type": "l2+dropout", "l2_lambda": 1e-4, "dropout_rate": 0.3},
]
    
results_reg = []
histories_reg = {}
models_reg = {}
    
input_dim = X_train_scaled.shape[1]
    
for cfg in reg_configs:
    print("=" * 70)
    print(f"Training model: {cfg['name']}")
    print(f"Regularization: {cfg['reg_type']} "
            f"(L2={cfg['l2_lambda']}, dropout={cfg['dropout_rate']})")
    
    model = build_wide_model_regularized(
        input_dim=input_dim,
        num_classes=num_classes,
        reg_type=cfg["reg_type"],
        l2_lambda=cfg["l2_lambda"],
        dropout_rate=cfg["dropout_rate"]
        )
    
    history = model.fit(
        X_train_scaled, y_train_cat,
        validation_data=(X_val_scaled, y_val_cat),
        epochs=40,
        batch_size=32,
        verbose=0
    )
    
    histories_reg[cfg["name"]] = history
    models_reg[cfg["name"]] = model
    
    # Predictions
    train_probs = model.predict(X_train_scaled, verbose=0)
    val_probs   = model.predict(X_val_scaled,   verbose=0)
    test_probs  = model.predict(X_test_scaled,  verbose=0)
    
    y_train_pred = np.argmax(train_probs, axis=1)
    y_val_pred   = np.argmax(val_probs,   axis=1)
    y_test_pred  = np.argmax(test_probs,  axis=1)
    
    train_acc = accuracy_score(y_train, y_train_pred)
    val_acc   = accuracy_score(y_val,   y_val_pred)
    test_acc  = accuracy_score(y_test,  y_test_pred)
    
    results_reg.append({
        "name": cfg["name"],
        "reg_type": cfg["reg_type"],
        "l2_lambda": cfg["l2_lambda"],
        "dropout_rate": cfg["dropout_rate"],
        "train_acc": train_acc,
        "val_acc": val_acc,
        "test_acc": test_acc
    })
    
    plot_training_history_classification(history)
    
    
    # Summary table
    results_reg_df = pd.DataFrame(results_reg).sort_values(
        "val_acc", ascending=False
    ).reset_index(drop=True)
    
    print("\nResults with different regularization techniques:")
    print(results_reg_df)

# Part 5: Optimizer comparison
def build_model_with_optimizer(input_dim, num_classes, optimizer):
    """Build the selected architecture with the given optimizer."""
    model = Sequential([
        keras.layers.Dense(256, activation="relu", input_shape=(input_dim,)),
        keras.layers.Dense(256, activation="relu"),
        keras.layers.Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer=optimizer,
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


optimizers_to_test = [
    ("sgd", SGD(learning_rate=0.001)),
    ("momentum", SGD(learning_rate=0.001, momentum=0.9)),
    ("rmsprop", RMSprop(learning_rate=0.001)),
    ("adam", Adam(learning_rate=0.001)),
]

results_opt = []

EPOCHS = 40
BATCH = 32

for name, opt in optimizers_to_test:
    print(f"\nTraining optimizer: {name}")

    model = build_model_with_optimizer(X_train_scaled.shape[1], num_classes, opt)

    history = model.fit(
        X_train_scaled, y_train_cat,
        validation_data=(X_val_scaled, y_val_cat),
        epochs=EPOCHS,
        batch_size=BATCH,
        verbose=0
    )

    # Evaluation
    val_loss, val_acc = model.evaluate(X_val_scaled, y_val_cat, verbose=0)
    test_loss, test_acc = model.evaluate(X_test_scaled, y_test_cat, verbose=0)

    results_opt.append({
        "Optimizer": name,
        "LR": float(opt.learning_rate.numpy()),
        "Val_Acc": round(val_acc, 4),
        "Test_Acc": round(test_acc, 4)
    })

    # Plot
    plot_training_history_classification(history)

# Results table
df_opt_results = pd.DataFrame(results_opt)
print(df_opt_results)

# Part 6: Hyperparameter exploration
# Model builder with hyperparameters
def build_model_hparams_clf(lr, dropout_rate):
    model = Sequential([
        Dense(256, activation="relu", input_dim=X_train_scaled.shape[1]),
        Dropout(dropout_rate),
        Dense(256, activation="relu"),
        Dropout(dropout_rate),
        Dense(num_classes, activation="softmax")
    ])

    optimizer = Adam(learning_rate=lr)

    model.compile(
        optimizer=optimizer,
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# Search space
param_space = {
    "lr":         [1e-4, 5e-4, 1e-3, 5e-3],
    "batch_size": [16, 32, 64],
    "dropout":    [0.1, 0.2, 0.3, 0.4]
}

all_combinations = list(itertools.product(
    param_space["lr"],
    param_space["batch_size"],
    param_space["dropout"]
))

print("Total possible combinations:", len(all_combinations))


# RANDOM SEARCH - try only 20
n_trials = 20
random.seed(seed)
random.shuffle(all_combinations)
configs_to_try = all_combinations[:n_trials]


# Training loop
hp_results = []

for idx, (lr, bs, dropout_rate) in enumerate(configs_to_try, start=1):

    config_name = f"lr={lr}, bs={bs}, dropout={dropout_rate}"

    print("\n" + "="*70)
    print(f"Configuration {idx}/{n_trials}")
    print(config_name)
    print("="*70)

    model = build_model_hparams_clf(lr=lr, dropout_rate=dropout_rate)

    history = model.fit(
        X_train_scaled, y_train_cat,
        validation_data=(X_val_scaled, y_val_cat),
        epochs=50,
        batch_size=bs,
        verbose=0
    )

    # Evaluation
    train_loss, train_acc = model.evaluate(X_train_scaled, y_train_cat, verbose=0)
    val_loss, val_acc     = model.evaluate(X_val_scaled,   y_val_cat,   verbose=0)
    test_loss, test_acc   = model.evaluate(X_test_scaled,  y_test_cat,  verbose=0)

    hp_results.append({
        "config": config_name,
        "lr": lr,
        "batch_size": bs,
        "dropout": dropout_rate,
        "train_acc": train_acc,
        "val_acc": val_acc,
        "test_acc": test_acc
    })


# Sorted results
hp_results_df = pd.DataFrame(hp_results)
hp_results_sorted = hp_results_df.sort_values("val_acc", ascending=False).reset_index(drop=True)

print(hp_results_sorted)

# Part 7: Final model and thorough evaluation
# Pick the best row from the search (already sorted by val_acc)
best = hp_results_sorted.iloc[0]

best_lr  = float(best["lr"])
best_bs  = int(best["batch_size"])
best_do  = float(best["dropout"])

print("Best configuration found:")
print(f"lr = {best_lr}, batch_size = {best_bs}, dropout = {best_do}")

# Rebuild the final model with those hyperparameters
def build_best_model(lr, dropout_rate):
    model = Sequential([
        Dense(256, activation="relu", input_dim=X_train_scaled.shape[1]),
        Dropout(dropout_rate),
        Dense(256, activation="relu"),
        Dropout(dropout_rate),
        Dense(num_classes, activation="softmax")
    ])

    optimizer = Adam(learning_rate=lr)
    model.compile(
        optimizer=optimizer,
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

best_model = build_best_model(lr=best_lr, dropout_rate=best_do)

# Merge train + validation to train the definitive model
X_train_full = np.concatenate([X_train_scaled, X_val_scaled], axis=0)
y_train_full_cat = np.concatenate([y_train_cat, y_val_cat], axis=0)

history_best = best_model.fit(
    X_train_full,
    y_train_full_cat,
    epochs=50,
    batch_size=best_bs,
    verbose=0,
    validation_data=(X_val_scaled, y_val_cat)  # optional, to see curves
)

# Final test evaluation
test_results = evaluate_classifier(best_model, X_test_scaled, y_test, class_names)
test_results

def permutation_importance_keras_classifier(model, X, y_true, n_repeats=10, random_state=seed):

    rng = np.random.RandomState(random_state)

    # If X is an array, wrap it as a DataFrame with generic columns
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(X.shape[1])])

    X = X.copy()
    y_true = np.array(y_true)

    # Base accuracy
    base_probs = model.predict(X, verbose=0)
    base_pred  = np.argmax(base_probs, axis=1)
    base_acc   = accuracy_score(y_true, base_pred)

    importances = []
    features = X.columns

    for col in features:
        acc_diffs = []

        for _ in range(n_repeats):
            X_perm = X.copy()
            shuffled = X_perm[col].values.copy()
            rng.shuffle(shuffled)
            X_perm[col] = shuffled

            perm_probs = model.predict(X_perm, verbose=0)
            perm_pred  = np.argmax(perm_probs, axis=1)
            perm_acc   = accuracy_score(y_true, perm_pred)

            # accuracy drop
            acc_diffs.append(base_acc - perm_acc)

        importances.append({
            "Feature": col,
            "Importance": np.mean(acc_diffs),
            "Std": np.std(acc_diffs)
        })

    importance_df = pd.DataFrame(importances).sort_values("Importance", ascending=False)
    return importance_df

y_test_int = np.argmax(y_test_cat, axis=1)

importance_df = permutation_importance_keras_classifier(
    best_model,
    X_test_scaled,
    y_test_int,
    n_repeats=10,
    random_state=seed
)

print(importance_df.head(15))

# Part 8: Conclusions

### Future improvements
#1. **CNN/CRNN on spectrograms** — convolutional models capture more discriminative genre patterns and could improve results significantly.
#2. **Audio-domain data augmentation** — increases robustness and reduces overfitting.

### Final conclusion
#The final model is **robust, consistent and well-regularized**, reaching ~75% test accuracy with a compact MLP on hand-crafted features.
#There is meaningful room for improvement with models better suited to finding patterns directly in audio (e.g. spectrogram CNNs).
