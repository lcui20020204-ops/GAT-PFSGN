import pandas as pd
import os
import keras
import stellargraph
from stellargraph.mapper import FullBatchNodeGenerator
from stellargraph.layer import GCN
from tensorflow import optimizers, losses, metrics
from keras import layers, losses, metrics, Model
from sklearn import preprocessing, model_selection
from IPython.display import display, HTML
import matplotlib.pyplot as plt
import tensorflow as tf
import random
import numpy as np
from keras.callbacks import EarlyStopping
import time

seed = 42
random.seed(seed)
np.random.seed(seed)
tf.random.set_seed(seed)

tf.random.set_seed(seed)
tf.compat.v1.set_random_seed(seed)

config = tf.compat.v1.ConfigProto(
    intra_op_parallelism_threads=1, inter_op_parallelism_threads=1
)
sess = tf.compat.v1.Session(graph=tf.compat.v1.get_default_graph(), config=config)
tf.compat.v1.keras.backend.set_session(sess)

tf.keras.backend.clear_session()
tf.keras.backend.set_image_data_format("channels_last")
tf.keras.backend.set_learning_phase(1)

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # 指定可见的GPU设备编号

train_edge = pd.read_csv(r'D:/Mydata/data3/data3.csv', sep=",", header=None, names=["source", "target"])
train_point = pd.read_csv(r'D:/Mydata/data3/data3fea.csv', sep=",",header=0)
trainpoint_feature_class = train_point.set_index("FID")
trainclassfile = trainpoint_feature_class["gridcode"]
point_feature_no_class = trainpoint_feature_class.drop(columns = "gridcode")
traindataset = stellargraph.StellarGraph({"point": point_feature_no_class}, {"edge": train_edge})
print(set(trainclassfile))
print(traindataset.info())


train_subjects= pd.read_csv(r'D:/Mydata/data3/data3train.csv', index_col='FID')
val_subjects = pd.read_csv(r'D:/Mydata/data3/data3val.csv', index_col='FID')
test_subjects = pd.read_csv(r'D:/Mydata/data3/data3test.csv', index_col='FID')

target_encoding = preprocessing.LabelBinarizer()
train_targets = target_encoding.fit_transform(train_subjects)
val_targets = target_encoding.transform(val_subjects)
test_targets = target_encoding.transform(test_subjects)

generator = FullBatchNodeGenerator(traindataset, method="gcn")
train_gen = generator.flow(train_subjects.index, train_targets)
gcn = GCN(
    layer_sizes=[32, 32],activations=['relu','linear']  ,generator=generator, dropout=0,
)
x_inp, x_out = gcn.in_out_tensors()
predictions = layers.Dense(units=train_targets.shape[1], activation="softmax")(x_out)
model = Model(inputs=x_inp, outputs=predictions)
model.compile(
    optimizer=optimizers.Adam(lr=0.005),
    loss=losses.categorical_crossentropy,
    metrics=["acc"],
)
val_gen = generator.flow(val_subjects.index, val_targets)
test_gen = generator.flow(test_subjects.index, test_targets)
history = model.fit(
    train_gen,
    epochs=120,
    validation_data=val_gen,
    verbose=2,
    shuffle=True,
)
stellargraph.utils.plot_history(history)
plt.show()

total_params = model.count_params()
print(f"Total number of parameters: {total_params}")
model.summary()


test_metrics = model.evaluate(test_gen)
print("\nTest Set Metrics:")
for name, val in zip(model.metrics_names, test_metrics):
    print("\t{}: {:0.4f}".format(name, val))
test_nodes = test_subjects.index
test_mapper = generator.flow(test_nodes)
test_predictions = model.predict(test_mapper)
test_nodes_predictions =  target_encoding.inverse_transform(test_predictions.squeeze())
df_test = pd.DataFrame({"Predicted": test_nodes_predictions, "ID": test_subjects.index})
outputpath=r'D:/Mydata/data3/data3GCN.csv'
df_test.to_csv(outputpath,sep=',',index=True,header=True)


