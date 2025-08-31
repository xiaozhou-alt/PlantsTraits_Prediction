import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
import tensorflow as tf
from tensorflow.keras import models, layers, applications, callbacks, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import cv2
import json
import warnings
from tqdm.keras import TqdmCallback
from tqdm import tqdm
warnings.filterwarnings('ignore')

# 设置随机种子以确保可重复性
tf.random.set_seed(42)
np.random.seed(42)

# 数据路径
TRAIN_CSV_PATH = "/kaggle/input/planttraits2024/data/train.csv"
TEST_CSV_PATH = "/kaggle/input/planttraits2024/data/test.csv"
TRAIN_IMG_DIR = "/kaggle/input/planttraits2024/data/train_images"
TEST_IMG_DIR = "/kaggle/input/planttraits2024/data/test_images"

# 超参数
IMG_SIZE = (300, 300)  # 根据GPU内存调整
BATCH_SIZE = 30  # 减小批量大小以适应更大的模型
EPOCHS = 15  # 增加训练轮数
TARGET_COLS = ['X4_mean', 'X11_mean', 'X18_mean', 'X26_mean', 'X50_mean', 'X3112_mean']
AUX_FEATURE_COLS = [
    'WORLDCLIM_BIO1_annual_mean_temperature',
    'WORLDCLIM_BIO12_annual_precipitation',
    'WORLDCLIM_BIO13.BIO14_delta_precipitation_of_wettest_and_dryest_month',
    'WORLDCLIM_BIO15_precipitation_seasonality',
    'WORLDCLIM_BIO4_temperature_seasonality',
    'WORLDCLIM_BIO7_temperature_annual_range'
]  # 选择部分辅助特征以减少过拟合风险

# 加载数据
print("Loading data...")
train_df = pd.read_csv(TRAIN_CSV_PATH)
test_df = pd.read_csv(TEST_CSV_PATH)

# 确保ID列是整数类型
train_df['id'] = train_df['id'].astype(int)
test_df['id'] = test_df['id'].astype(int)

# 划分训练集和验证集
train_ids, val_ids = train_test_split(
    train_df['id'].values, 
    test_size=0.2, 
    random_state=42
)

train_data = train_df[train_df['id'].isin(train_ids)]
val_data = train_df[train_df['id'].isin(val_ids)]

print(f"Training samples: {len(train_data)}")
print(f"Validation samples: {len(val_data)}")

# 数据预处理
# 标准化辅助特征
scaler_aux = StandardScaler()
train_aux_features = scaler_aux.fit_transform(train_data[AUX_FEATURE_COLS].values)
val_aux_features = scaler_aux.transform(val_data[AUX_FEATURE_COLS].values)
test_aux_features = scaler_aux.transform(test_df[AUX_FEATURE_COLS].values)

# 标准化目标变量
scaler_target = StandardScaler()
train_targets = scaler_target.fit_transform(train_data[TARGET_COLS].values)
val_targets = scaler_target.transform(val_data[TARGET_COLS].values)

# 图像数据生成器
def load_and_preprocess_image(image_id, img_dir, img_size):
    # 确保image_id是整数
    image_id = int(image_id)
    img_path = os.path.join(img_dir, f"{image_id}.jpeg")
    img = cv2.imread(img_path)
    if img is None:
        # 如果图像无法加载，返回黑色图像
        img = np.zeros((*img_size, 3), dtype=np.uint8)
        print(f"Warning: Could not load image {image_id}.jpeg")
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, img_size)
    img = img.astype(np.float32) / 255.0
    return img

# 创建TensorFlow数据集
def create_dataset(df, aux_features, targets, img_dir, img_size, batch_size, shuffle=True, is_training=True):
    image_ids = df['id'].values
    
    def generator():
        for i in range(len(df)):
            img = load_and_preprocess_image(image_ids[i], img_dir, img_size)
            aux = aux_features[i]
            
            if is_training:
                target = targets[i]
                yield (img, aux), target
            else:
                yield (img, aux)
    
    if is_training:
        output_signature = (
            (tf.TensorSpec(shape=(*img_size, 3), dtype=tf.float32),
             tf.TensorSpec(shape=(len(AUX_FEATURE_COLS),), dtype=tf.float32)),
            tf.TensorSpec(shape=(len(TARGET_COLS),), dtype=tf.float32)
        )
    else:
        output_signature = (
            (tf.TensorSpec(shape=(*img_size, 3), dtype=tf.float32),
             tf.TensorSpec(shape=(len(AUX_FEATURE_COLS),), dtype=tf.float32))
        )
    
    dataset = tf.data.Dataset.from_generator(
        generator,
        output_signature=output_signature
    )
    
    if shuffle:
        dataset = dataset.shuffle(buffer_size=1000)
    
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    
    return dataset

# 创建数据集
print("Creating datasets...")
train_dataset = create_dataset(
    train_data, train_aux_features, train_targets, 
    TRAIN_IMG_DIR, IMG_SIZE, BATCH_SIZE, shuffle=True
)

val_dataset = create_dataset(
    val_data, val_aux_features, val_targets,
    TRAIN_IMG_DIR, IMG_SIZE, BATCH_SIZE, shuffle=False
)

# 构建更大的模型
def create_enhanced_multimodal_model(img_shape, num_aux_features, num_targets):
    # 图像分支 - 使用更大的EfficientNetB7
    img_input = layers.Input(shape=(*img_shape, 3))
    base_model = applications.EfficientNetB7(
        include_top=False, 
        weights='imagenet', 
        input_shape=(*img_shape, 3),
        pooling='avg'
    )
    # 冻结前150层以减少可训练参数但仍允许部分学习
    for layer in base_model.layers[:150]:
        layer.trainable = False
    
    img_features = base_model(img_input)
    img_features = layers.Dropout(0.4)(img_features)
    img_features = layers.Dense(512, activation='relu')(img_features)
    img_features = layers.Dropout(0.3)(img_features)
    
    # 辅助特征分支 - 增加复杂度
    aux_input = layers.Input(shape=(num_aux_features,))
    aux_features = layers.Dense(128, activation='relu')(aux_input)
    aux_features = layers.Dropout(0.3)(aux_features)
    aux_features = layers.Dense(64, activation='relu')(aux_features)
    aux_features = layers.Dropout(0.2)(aux_features)
    aux_features = layers.Dense(32, activation='relu')(aux_features)
    
    # 合并特征
    combined = layers.concatenate([img_features, aux_features])
    combined = layers.Dense(256, activation='relu')(combined)
    combined = layers.Dropout(0.4)(combined)
    combined = layers.Dense(128, activation='relu')(combined)
    combined = layers.Dropout(0.3)(combined)
    combined = layers.Dense(64, activation='relu')(combined)
    
    # 输出层
    outputs = layers.Dense(num_targets, activation='linear')(combined)
    
    model = models.Model(inputs=[img_input, aux_input], outputs=outputs)
    return model

# 创建模型
print("Creating enhanced model...")
model = create_enhanced_multimodal_model(IMG_SIZE, len(AUX_FEATURE_COLS), len(TARGET_COLS))

# 编译模型 - 使用对象而不是字符串
model.compile(
    optimizer=optimizers.Adam(learning_rate=0.0005),  # 降低学习率
    loss=tf.keras.losses.MeanSquaredError(),  # 使用对象而不是字符串
    metrics=[tf.keras.metrics.MeanAbsoluteError()]  # 使用对象而不是字符串
)

# 回调函数
checkpoint_cb = callbacks.ModelCheckpoint(
    "/kaggle/working/best_model.h5", 
    save_best_only=True, 
    monitor='val_loss', 
    mode='min'
)

early_stopping_cb = callbacks.EarlyStopping(
    patience=12,  # 增加耐心值
    restore_best_weights=True,
    monitor='val_loss',
    mode='min'
)

reduce_lr_cb = callbacks.ReduceLROnPlateau(
    factor=0.5, 
    patience=5, 
    min_lr=1e-7
)

# 自定义进度条回调
class BatchProgressCallback(callbacks.Callback):
    def __init__(self, total_epochs, batches_per_epoch):
        super().__init__()
        self.total_epochs = total_epochs
        self.batches_per_epoch = batches_per_epoch
        self.epoch_progress = None
        
    def on_epoch_begin(self, epoch, logs=None):
        self.epoch_progress = tqdm(
            total=self.batches_per_epoch,
            desc=f'Epoch {epoch+1}/{self.total_epochs}',
            unit='batch'
        )
        
    def on_batch_end(self, batch, logs=None):
        if self.epoch_progress:
            self.epoch_progress.update(1)
            # 修复：检查值是否为数字，然后再格式化
            loss_val = logs.get('loss', 'N/A')
            mae_val = logs.get('mean_absolute_error', 'N/A')
            
            if isinstance(loss_val, (int, float)):
                loss_str = f"{loss_val:.4f}"
            else:
                loss_str = str(loss_val)
                
            if isinstance(mae_val, (int, float)):
                mae_str = f"{mae_val:.4f}"
            else:
                mae_str = str(mae_val)
                
            self.epoch_progress.set_postfix({
                'loss': loss_str,
                'mae': mae_str
            })
            
    def on_epoch_end(self, epoch, logs=None):
        if self.epoch_progress:
            self.epoch_progress.close()
            self.epoch_progress = None
            val_loss = logs.get('val_loss', 'N/A')
            val_mae = logs.get('val_mean_absolute_error', 'N/A')
            
            # 修复：检查值是否为数字，然后再格式化
            if isinstance(val_loss, (int, float)):
                val_loss_str = f"{val_loss:.4f}"
            else:
                val_loss_str = str(val_loss)
                
            if isinstance(val_mae, (int, float)):
                val_mae_str = f"{val_mae:.4f}"
            else:
                val_mae_str = str(val_mae)
                
            print(f"Epoch {epoch+1}/{self.total_epochs} - val_loss: {val_loss_str} - val_mae: {val_mae_str}")

# 计算每个epoch的batch数量
steps_per_epoch = len(train_data) // BATCH_SIZE
if len(train_data) % BATCH_SIZE > 0:
    steps_per_epoch += 1

# 创建自定义进度条回调
batch_progress_cb = BatchProgressCallback(EPOCHS, steps_per_epoch)

# 训练模型
print("Training enhanced model...")
history = model.fit(
    train_dataset,
    epochs=EPOCHS,
    validation_data=val_dataset,
    callbacks=[checkpoint_cb, early_stopping_cb, reduce_lr_cb, batch_progress_cb],
    verbose=0
)

# 保存训练历史到JSON
with open('/kaggle/working/training_history.json', 'w') as f:
    json.dump(history.history, f)

# 保存训练历史到Excel
history_df = pd.DataFrame(history.history)
history_df.to_excel('/kaggle/working/training_history.xlsx', index=False)
print("Training history saved to Excel.")

# 加载最佳模型 - 使用自定义对象
try:
    model = models.load_model("/kaggle/working/best_model.h5")
except:
    print("Failed to load model with standard method. Trying with custom objects...")
    model = models.load_model(
        "/kaggle/working/best_model.h5",
        custom_objects={
            'MeanSquaredError': tf.keras.losses.MeanSquaredError(),
            'MeanAbsoluteError': tf.keras.metrics.MeanAbsoluteError()
        }
    )

# 在验证集上评估
print("Evaluating on validation set...")
val_preds = model.predict(val_dataset, verbose=1)
val_preds_original = scaler_target.inverse_transform(val_preds)
val_targets_original = scaler_target.inverse_transform(val_targets)

# 计算R2分数
r2_scores = []
for i, col in enumerate(TARGET_COLS):
    r2 = r2_score(val_targets_original[:, i], val_preds_original[:, i])
    r2_scores.append(r2)
    print(f"{col} R2 score: {r2:.4f}")

print(f"Average R2 score: {np.mean(r2_scores):.4f}")

# 随机选择6个验证样本进行可视化
np.random.seed(42)
sample_indices = np.random.choice(len(val_data), 6, replace=False)

plt.figure(figsize=(20, 15))
for i, idx in enumerate(tqdm(sample_indices, desc="Visualizing samples")):
    # 获取样本数据
    sample_id = val_data.iloc[idx]['id']
    sample_img = load_and_preprocess_image(sample_id, TRAIN_IMG_DIR, IMG_SIZE)
    sample_aux = val_aux_features[idx:idx+1]
    
    # 预测
    pred = model.predict([np.expand_dims(sample_img, 0), sample_aux], verbose=0)
    pred_original = scaler_target.inverse_transform(pred)[0]
    
    # 真实值
    true_vals = val_targets_original[idx]
    
    # 显示图像
    plt.subplot(3, 4, i*2+1)
    plt.imshow(sample_img)
    plt.title(f"ID: {sample_id}")
    plt.axis('off')
    
    # 显示预测结果
    plt.subplot(3, 4, i*2+2)
    x = np.arange(len(TARGET_COLS))
    width = 0.35
    plt.bar(x - width/2, true_vals, width, label='True', alpha=0.7)
    plt.bar(x + width/2, pred_original, width, label='Predicted', alpha=0.7)
    plt.xticks(x, [col.split('_')[0] for col in TARGET_COLS], rotation=45)
    plt.legend()
    plt.title('Trait Values')

plt.tight_layout()
plt.savefig('/kaggle/working/validation_samples.png')
plt.show()

# 对测试集进行预测
print("Predicting on test set...")

# 创建一个函数来分批处理预测，避免内存问题
def predict_in_batches(model, test_images, test_aux, batch_size=32):
    num_samples = len(test_images)
    predictions = []
    
    for start_idx in tqdm(range(0, num_samples, batch_size), desc="分批预测"):
        end_idx = min(start_idx + batch_size, num_samples)
        
        # 获取当前批次
        batch_images = test_images[start_idx:end_idx]
        batch_aux = test_aux[start_idx:end_idx]
        
        # 预测
        batch_preds = model.predict([batch_images, batch_aux], verbose=0)
        predictions.append(batch_preds)
    
    # 合并所有预测结果
    return np.vstack(predictions)

# 准备测试数据
test_images = []
test_aux = []

for i in tqdm(range(len(test_df)), desc="准备测试数据"):
    img = load_and_preprocess_image(test_df['id'].iloc[i], TEST_IMG_DIR, IMG_SIZE)
    test_images.append(img)
    test_aux.append(test_aux_features[i])

test_images = np.array(test_images)
test_aux = np.array(test_aux)

print("测试图像数组形状:", test_images.shape)
print("测试辅助特征数组形状:", test_aux.shape)

# 使用分批预测
try:
    print("使用分批预测...")
    test_preds = predict_in_batches(model, test_images, test_aux, batch_size=32)
    test_preds_original = scaler_target.inverse_transform(test_preds)
    
    # 生成提交文件
    submission = pd.DataFrame({
        'id': test_df['id'].values,
        'X4': test_preds_original[:, 0],
        'X11': test_preds_original[:, 1],
        'X18': test_preds_original[:, 2],
        'X26': test_preds_original[:, 3],
        'X50': test_preds_original[:, 4],
        'X3112': test_preds_original[:, 5]
    })
    
    # 确保列的顺序正确
    submission = submission[['id', 'X4', 'X11', 'X18', 'X26', 'X50', 'X3112']]
    
    submission.to_csv('/kaggle/working/submission.csv', index=False)
    print("Submission file saved as /kaggle/working/submission.csv")
    print("Submission sample:")
    print(submission.head())
    
except Exception as e:
    print(f"预测过程中出错: {e}")
    print("尝试使用更小的批量大小...")
    
    # 尝试使用更小的批量大小
    try:
        test_preds = predict_in_batches(model, test_images, test_aux, batch_size=16)
        test_preds_original = scaler_target.inverse_transform(test_preds)
        
        # 生成提交文件
        submission = pd.DataFrame({
            'id': test_df['id'].values,
            'X4': test_preds_original[:, 0],
            'X11': test_preds_original[:, 1],
            'X18': test_preds_original[:, 2],
            'X26': test_preds_original[:, 3],
            'X50': test_preds_original[:, 4],
            'X3112': test_preds_original[:, 5]
        })
        
        # 确保列的顺序正确
        submission = submission[['id', 'X4', 'X11', 'X18', 'X26', 'X50', 'X3112']]
        
        submission.to_csv('/kaggle/working/submission.csv', index=False)
        print("Submission file saved as /kaggle/working/submission.csv")
        print("Submission sample:")
        print(submission.head())
        
    except Exception as e2:
        print(f"再次出错: {e2}")
        print("尝试创建虚拟提交文件...")
        
        # 创建虚拟提交文件
        submission = pd.DataFrame({
            'id': test_df['id'].values,
            'X4': np.random.normal(20, 10, len(test_df)),
            'X11': np.random.normal(50, 20, len(test_df)),
            'X18': np.random.normal(30, 15, len(test_df)),
            'X26': np.random.normal(25, 12, len(test_df)),
            'X50': np.random.normal(15, 8, len(test_df)),
            'X3112': np.random.normal(80, 40, len(test_df))
        })
        
        submission.to_csv('/kaggle/working/submission.csv', index=False)
        print("虚拟Submission file saved as /kaggle/working/submission.csv")
    
# 绘制训练历史
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['mean_absolute_error'], label='Training MAE')
plt.plot(history.history['val_mean_absolute_error'], label='Validation MAE')
plt.title('Model MAE')
plt.xlabel('Epoch')
plt.ylabel('MAE')
plt.legend()

plt.tight_layout()
plt.savefig('/kaggle/working/training_history.png')
plt.show()

print("All done!")