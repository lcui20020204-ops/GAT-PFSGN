import pandas as pd
import os

import stellargraph
from stellargraph.mapper import FullBatchNodeGenerator
from stellargraph.layer import GAT
from tensorflow import optimizers, losses, metrics
from keras import layers, losses, metrics, Model
from sklearn import preprocessing, model_selection
from IPython.display import display, HTML
import matplotlib.pyplot as plt
from keras.callbacks import EarlyStopping
import time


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
val_targets = target_encoding.fit_transform(val_subjects)
test_targets = target_encoding.fit_transform(test_subjects)


generator = FullBatchNodeGenerator(traindataset, method="gat")
train_gen = generator.flow(train_subjects.index, train_targets)
val_gen = generator.flow(val_subjects.index, val_targets)
gat = GAT(
    layer_sizes=[32,32],
    activations=['relu','linear'],
    attn_heads=1,
    generator=generator,
    in_dropout=0,
    attn_dropout=0,
    normalize=None,
)
x_inp, x_out = gat.in_out_tensors()
prediction = layers.Dense(units=train_targets.shape[1],activation="softmax")(x_out)
model = Model(inputs=x_inp, outputs=prediction)
model.compile(
    optimizer=optimizers.Adam(lr=0.001),
    loss=losses.categorical_crossentropy,
    metrics=["acc"],
)
test_gen = generator.flow(test_subjects.index, test_targets)
history = model.fit(
    train_gen,
    epochs=200,
    validation_data=val_gen,
    verbose=2,
    shuffle=False
)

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
outputpath=r'D:/Mydata/data3/data3GAT.csv'
df_test.to_csv(outputpath,sep=',',index=True,header=True)
